# Copyright 2026 Stephen Meisenbacher
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Tuple, Dict, Any, Optional, Generator
import torch
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass
import multiprocessing as mp
import threading
import queue
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer, CrossEncoder

from .base import get_device_settings, get_sentence_splitter, get_optimal_attn_implementation, filter_valid_sentence
from .cache import PersistentMatchCache
from .config import MODEL_CACHE, logger, GLOBAL_SETTINGS
from .utils import progress_bar
from .taxonomy import Taxonomy, load_default_taxonomy
from .skill_pipeline import SkillPipeline, SkillPipelineConfig

def get_shared_model(model_name: str, device: str, token: Optional[str] = None) -> SentenceTransformer:
    torch_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if model_name not in MODEL_CACHE:
        model = SentenceTransformer(model_name, device=device, token=token, model_kwargs={"dtype": torch_dtype})
        model.max_seq_length = 128
        model.tokenizer.model_max_length = 128
        MODEL_CACHE[model_name] = model
    return MODEL_CACHE[model_name]

def get_shared_cross_encoder(model_name: str, device: str, token: Optional[str] = None, attn_backend: str = "sdpa") -> CrossEncoder:
    key = f"ce_{model_name}"
    torch_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if key not in MODEL_CACHE:
        MODEL_CACHE[key] = CrossEncoder(model_name, device=device, token=token, activation_fn=torch.nn.Sigmoid(), model_kwargs={"attn_implementation": attn_backend, "dtype": torch_dtype})
    return MODEL_CACHE[key]

@torch.inference_mode()
def cross_encoder_predict(
    cross_encoder: CrossEncoder,
    pairs: List[Tuple[str, str]],
    batch_size: int = 1024,
    show_progress_bar: bool = True
) -> np.ndarray:
    """Direct batched execution of CE."""
    if not pairs:
        return np.array([], dtype=np.float32)

    lengths = [len(p[0]) + len(p[1]) for p in pairs]
    sort_order = np.argsort(lengths)

    sorted_pairs = [pairs[i] for i in sort_order]
    device = cross_encoder.device
    use_cuda = "cuda" in str(device)
    autocast_dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    tokenizer = cross_encoder.tokenizer
    model = cross_encoder.model
    model.eval()
    max_len = getattr(cross_encoder, "max_length", None) or 128

    all_scores: List[np.ndarray] = []
    pbar = progress_bar(
        range(0, len(sorted_pairs), batch_size),
        total=(len(sorted_pairs) + batch_size - 1) // batch_size,
        desc="CE Reranking",
    ) if show_progress_bar else range(0, len(sorted_pairs), batch_size)

    for b_start in pbar:
        batch = sorted_pairs[b_start : b_start + batch_size]
        texts_a = [p[0] for p in batch]
        texts_b = [p[1] for p in batch]

        encoded = tokenizer(
            texts_a,
            texts_b,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        if use_cuda:
            encoded = {k: v.pin_memory().to(device, non_blocking=True) for k, v in encoded.items()}
        else:
            encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.autocast(
            device_type="cuda" if use_cuda else "cpu",
            dtype=autocast_dtype,
            enabled=use_cuda,
        ):
            logits = model(**encoded).logits.squeeze(-1)
            probs = torch.sigmoid(logits) if isinstance(getattr(cross_encoder, "activation_fn", None), torch.nn.Sigmoid) else logits

        all_scores.append(probs.to(torch.float32).cpu().numpy())

    scores = np.concatenate(all_scores, axis=0).reshape(-1)
    unsort = np.empty_like(sort_order)
    unsort[sort_order] = np.arange(len(sort_order))
    return scores[unsort]

def condition_query(q: str) -> str:
    words = q.strip().split()
    if len(words) <= 5 and not any(w.endswith(('.', '!', '?')) for w in words):
        return f"Experience with {q}"
    return q

@dataclass
class MatchResult:
    task_id: str
    task: str
    score: float
    query_text: Optional[str] = None
    verification_score: Optional[float] = None

class Match:
    def __init__(
        self,
        embedding_model: str = "ibm-granite/granite-embedding-english-r2",
        cross_encoder_model: str = "cross-encoder/ettin-reranker-150m-v1",
        classification_model: str = "sjmeis/skill-classifier-small-v3.5",
        nli_model: Optional[str] = "cross-encoder/nli-deberta-v3-xsmall",
        hf_token: Optional[str] = None,
        default_taxonomies: Optional[List[str]] = ("tasks", "skills", "ai", "title"),
        query_prefix: str = "",
        document_prefix: str = "",
        initial_top_n: int = 15,
        threshold: float = 0.60,
        cross_temp: float = 1.0,
        cross_shift: float = 5.0,
        rewrite: bool = True,
        skill_pipeline_config: Optional[SkillPipelineConfig] = None,
        cache_db_path: Optional[str] = None,
        cache_read_only: bool = False
    ) -> None:
        logger.info("Initializing Match pipeline...")
        self.device, self.batch_size = get_device_settings()
        self.num_workers = 1 if GLOBAL_SETTINGS.get("single_threaded", False) else int(mp.cpu_count() / 2)
        self.attn_backend = get_optimal_attn_implementation()

        self.threshold = threshold
        self.initial_top_n = initial_top_n
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.cross_temp = cross_temp
        self.cross_shift = cross_shift
        self.hf_token = hf_token

        # Bi-encoder and task embeddings
        logger.info("Setting up bi-encoder and taxonomies...")
        self.embedding_model_name = embedding_model
        self.embedding_model = get_shared_model(embedding_model, self.device, token=self.hf_token)

        self._taxonomies: Dict[str, Taxonomy] = {}
        if default_taxonomies:
            for tax_name in default_taxonomies:
                tax_instance = load_default_taxonomy(tax_name)
                self.register_taxonomy(tax_instance)

        # Candidate extraction pipeline
        logger.info("Setting up candidate extraction classifier...")

        torch_dtype = (torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16)
        self.clf_model = AutoModelForSequenceClassification.from_pretrained(
                classification_model,
                token=self.hf_token,
                torch_dtype=torch_dtype,
                attn_implementation=self.attn_backend,
            ).to(self.device)
        self.clf_model.eval()
        self.clf_tokenizer = AutoTokenizer.from_pretrained(classification_model, use_fast=True, max_length=64, truncation=True, token=self.hf_token)

        # Cross-Encoder Reranker
        self.cross_encoder = None
        if cross_encoder_model:
            logger.info(f"Loading Cross-Encoder reranker: {cross_encoder_model}...")
            self.cross_encoder = get_shared_cross_encoder(cross_encoder_model, self.device, token=self.hf_token, attn_backend=self.attn_backend)

        # NLI Model for verification
        self.nli_tokenizer = None
        self.nli_model = None
        self.entail_idx = None
        self.neutral_idx = None
        if nli_model:
            logger.info(f"Setting up NLI verification engine: {nli_model}...")
            self._init_nli(nli_model)

        # Rewriting Model
        self.rewrite = rewrite
        self.skill_pipeline_config = skill_pipeline_config or SkillPipelineConfig()
        self.skill_pipeline: Optional[SkillPipeline] = None

        if self.rewrite and self.skill_pipeline_config.skill_normalization_enabled:
            self.skill_pipeline = SkillPipeline(
                config=self.skill_pipeline_config,
                device=self.device,
                hf_token=self.hf_token,
            )

        # Rewrite, Cross-Encoder, and NLI caches
        self._rewrite_cache: Dict[str, List[str]] = {}
        self._ce_cache: Dict[Tuple[str, str], List[Tuple[int, float]]] = {}
        self._nli_cache: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        self._max_cache_size = 500_000
        self._disk_cache: Optional[PersistentMatchCache] = (
            PersistentMatchCache(cache_db_path, read_only=cache_read_only)
            if cache_db_path
            else None
        )

        logger.info("Match initialized successfully.")

    def _init_nli(self, nli_model_name: str) -> None:
        self.nli_tokenizer = AutoTokenizer.from_pretrained(nli_model_name, use_fast=True)

        is_deberta = "deberta" in nli_model_name.lower()
        attn_backend = "eager" if is_deberta else self.attn_backend

        torch_dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        self.nli_model = AutoModelForSequenceClassification.from_pretrained(
                nli_model_name,
                token=self.hf_token,
                dtype=torch_dtype,
                attn_implementation=attn_backend
            ).to(self.device)
        self.nli_model.eval()

        id2label = {v.lower(): k for k, v in self.nli_model.config.id2label.items()}
        self.entail_idx = id2label.get("entailment", 0)
        self.neutral_idx = id2label.get("neutral", 1)
        self.contra_idx = id2label.get("contradiction", 2 if self.entail_idx != 2 and self.neutral_idx != 2 else 0)

    def _prep_chunk_cpu(self, texts: List[str]) -> List[str]:
        """Stage 1 (CPU): Clean raw documents ahead of GPU segmentation."""
        from .base import clean_text
        return [clean_text(t) for t in texts]

    def _score_and_verify_from_embeddings(
        self,
        unique_queries: List[str],
        query_embeddings: torch.Tensor,
        all_data: List[Tuple[int, str]],
        inverse_map: np.ndarray,
        taxonomy_name: str,
        top_k: Optional[int] = None,
        verify_nli: bool = False,
        nli_skip_threshold: float = 0.90,
    ) -> List[Dict[str, Any]]:
        """
        Runs coarse retrieval (from pre-encoded query embeddings), RRF, CE rerank, cutoff, and optional NLI.
        Also use cross-chunk caching for speedup.
        """
        if taxonomy_name not in self._taxonomies:
            raise KeyError(
                f"Taxonomy '{taxonomy_name}' is not registered. Registered: {list(self._taxonomies.keys())}"
            )

        tax = self._taxonomies[taxonomy_name]
        U = len(unique_queries)
        use_cuda = "cuda" in str(self.device)
        autocast_dtype = (
            torch.bfloat16
            if (use_cuda and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        # Split unique queries into cached vs. uncached
        uncached_u_indices: List[int] = []
        cached_results_by_u: Dict[int, List[Tuple[int, float]]] = {}
        ram_missed_u: List[int] = []

        # Check RAM cache
        for u_i, q_str in enumerate(unique_queries):
            cached = self._ce_cache.get((taxonomy_name, q_str))
            if cached is not None:
                cached_results_by_u[u_i] = cached
            else:
                ram_missed_u.append(u_i)

        # Check disk cache
        if ram_missed_u and self._disk_cache is not None:
            missed_strs = [unique_queries[u_i] for u_i in ram_missed_u]
            disk_hits = self._disk_cache.get_ce(taxonomy_name, missed_strs)
            for u_i in ram_missed_u:
                q_str = unique_queries[u_i]
                hit = disk_hits.get(q_str)
                if hit is not None:
                    cached_results_by_u[u_i] = hit
                    if len(self._ce_cache) < self._max_cache_size:
                        self._ce_cache[(taxonomy_name, q_str)] = hit
                else:
                    uncached_u_indices.append(u_i)
        else:
            uncached_u_indices = ram_missed_u

        # Only run retrieval + CE on uncached queries
        if uncached_u_indices:
            uncached_queries = [unique_queries[i] for i in uncached_u_indices]
            U_new = len(uncached_u_indices)

            logger.info(
                f"[{taxonomy_name}] Retrieval/CE: {U_new} uncached | "
                f"{U - U_new} cache hits"
            )

            # Coarse retrieval
            logger.info(f"[{taxonomy_name}] Running coarse retrieval...")
            with torch.inference_mode():
                idx_tensor = torch.tensor(uncached_u_indices, dtype=torch.long, device=query_embeddings.device)
                q_embed = query_embeddings.index_select(0, idx_tensor).to(self.device, dtype=autocast_dtype)
                k_pool = min(self.initial_top_n * 2, tax.embeddings.shape[0])

                with torch.autocast(
                    device_type="cuda" if use_cuda else "cpu",
                    dtype=autocast_dtype,
                    enabled=use_cuda,
                ):
                    sim_matrix = torch.mm(q_embed, tax.embeddings_T)
                    dense_top_scores, dense_top_indices_gpu = torch.topk(
                        sim_matrix, k=k_pool, dim=1
                    )
                del sim_matrix

                confident_mask = dense_top_scores[:, 0] >= 0.85
                uncertain_indices = torch.where(~confident_mask)[0].cpu().tolist()
                fused_cand_gpu = dense_top_indices_gpu[:, : self.initial_top_n].clone()

                if uncertain_indices:
                    uncertain_texts = [uncached_queries[i] for i in uncertain_indices]
                    bm25_top_indices_gpu = tax.bm25.query_topk(uncertain_texts, k=k_pool)

                    sub_dense = dense_top_indices_gpu[uncertain_indices]
                    sub_M = len(uncertain_indices)

                    combined_cands = torch.cat([sub_dense, bm25_top_indices_gpu], dim=1)
                    ranks = torch.arange(1, k_pool + 1, device=self.device, dtype=torch.float32)
                    rrf_weights = 1.0 / (60.0 + ranks)
                    combined_weights = (
                        torch.cat([rrf_weights, rrf_weights]).unsqueeze(0).expand(sub_M, -1)
                    )

                    fused_scores = torch.zeros(
                        (sub_M, len(tax.codes_arr)), device=self.device, dtype=torch.float32
                    )
                    fused_scores.scatter_add_(1, combined_cands, combined_weights)
                    _, sub_fused = torch.topk(fused_scores, k=self.initial_top_n, dim=1)

                    fused_cand_gpu[uncertain_indices] = sub_fused
                    del fused_scores, bm25_top_indices_gpu, combined_cands, combined_weights

                dense_top_scores_cpu = (
                    dense_top_scores[:, : self.initial_top_n].to(torch.float32).cpu().numpy()
                )
                dense_top_indices_cpu = (
                    dense_top_indices_gpu[:, : self.initial_top_n].cpu().numpy()
                )
                del dense_top_scores, dense_top_indices_gpu

            fused_cand_unique = fused_cand_gpu.cpu().numpy()
            del fused_cand_gpu

            # Prune low-confidence dense matches to save CE runtime
            K = self.initial_top_n
            MIN_KEEP_TOP_N = min(5, K)
            DENSE_SCORE_FLOOR = 0.50

            ce_pairs: List[Tuple[str, str]] = []
            surviving_coords: List[Tuple[int, int]] = []

            for local_i in range(U_new):
                conditioned_q = condition_query(uncached_queries[local_i])
                dense_lookup = {
                    int(c): float(s)
                    for c, s in zip(dense_top_indices_cpu[local_i], dense_top_scores_cpu[local_i])
                }
                for rank_pos in range(K):
                    c_idx = int(fused_cand_unique[local_i, rank_pos])
                    bi_score = dense_lookup.get(c_idx, 0.0)
                    if rank_pos < MIN_KEEP_TOP_N or bi_score >= DENSE_SCORE_FLOOR:
                        ce_pairs.append((conditioned_q, tax.ce_targets[c_idx]))
                        surviving_coords.append((local_i, rank_pos))

            # Cross-Encoder Rerank
            logger.info(f"[{taxonomy_name}] Re-ranking {len(ce_pairs)} pairs...")
            raw_ce_preds = cross_encoder_predict(
                self.cross_encoder,
                ce_pairs,
                batch_size=1024,
                show_progress_bar=GLOBAL_SETTINGS.get("show_progress", True)
            )
            raw_arr = np.asarray(raw_ce_preds, dtype=np.float32)

            is_already_prob = isinstance(
                getattr(self.cross_encoder, "activation_fn", None), torch.nn.Sigmoid
            )
            if is_already_prob:
                if abs(self.cross_temp - 1.0) > 1e-3 or abs(self.cross_shift) > 1e-3:
                    eps = 1e-7
                    clipped = np.clip(raw_arr, eps, 1.0 - eps)
                    logits = np.log(clipped / (1.0 - clipped))
                    scaled_scores = 1.0 / (
                        1.0 + np.exp(-(logits - self.cross_shift) / max(self.cross_temp, 1e-3))
                    )
                else:
                    scaled_scores = raw_arr
            else:
                scaled_scores = 1.0 / (
                    1.0 + np.exp(-(raw_arr - self.cross_shift) / max(self.cross_temp, 1e-3))
                )

            new_query_cand_scores = np.zeros((U_new, K), dtype=np.float32)
            for (local_i, rank_pos), score in zip(surviving_coords, scaled_scores):
                new_query_cand_scores[local_i, rank_pos] = score

            new_disk_ce: Dict[str, List[Tuple[int, float]]] = {}
            for local_i, u_i in enumerate(uncached_u_indices):
                scores_row = new_query_cand_scores[local_i]
                cands_row = fused_cand_unique[local_i]
                sort_order = np.argsort(-scores_row)

                kept: List[Tuple[int, float]] = []
                for idx in sort_order:
                    sc = float(scores_row[idx])
                    if sc < self.threshold:
                        break
                    kept.append((int(cands_row[idx]), sc))

                q_str = unique_queries[u_i]
                cached_results_by_u[u_i] = kept
                new_disk_ce[q_str] = kept
                if len(self._ce_cache) < self._max_cache_size:
                    self._ce_cache[(taxonomy_name, q_str)] = kept

            if self._disk_cache is not None and new_disk_ce:
                self._disk_cache.put_ce(taxonomy_name, new_disk_ce)
        else:
            logger.info(f"[{taxonomy_name}] Retrieval/CE: 100% cache hit ({U} queries)")

        # Apply cutoff
        selected_records: List[Dict[str, Any]] = []
        for i, (d_idx, q_sent) in enumerate(all_data):
            u_idx = int(inverse_map[i])
            sorted_pairs = cached_results_by_u[u_idx]
            if not sorted_pairs:
                continue

            sorted_scores = [sc for _, sc in sorted_pairs]
            cutoff = (
                min(top_k, len(sorted_pairs))
                if top_k is not None
                else self._find_adaptive_elbow(sorted_scores)
            )

            for c_idx, sc in sorted_pairs[:cutoff]:
                selected_records.append(
                    {
                        "orig_doc_idx": d_idx,
                        "query_sent": q_sent,
                        "tax_idx": c_idx,
                        "code": tax.codes_arr[c_idx],
                        "text": tax.texts_arr[c_idx],
                        "score": sc,
                        "nli_data": None
                    }
                )

        # Optional NLI verification
        if verify_nli and self.nli_model and selected_records:
            records_to_verify: List[Dict[str, Any]] = []
            verify_indices: List[int] = []
            for idx, r in enumerate(selected_records):
                if r["score"] >= nli_skip_threshold:
                    r["nli_data"] = {
                        "entailment_prob": 1.0,
                        "neutral_prob": 0.0,
                        "contradiction_prob": 0.0,
                        "margin": 1.0,
                        "verified": True,
                    }
                else:
                    records_to_verify.append(r)
                    verify_indices.append(idx)

            if records_to_verify:
                nli_scores = self._score_nli_entailment(
                    records_to_verify,
                    tax=tax,
                    batch_size=1024,
                    min_entail_prob=0.40,
                    max_contradiction_prob=0.20,
                )
                for idx, n_data in zip(verify_indices, nli_scores):
                    selected_records[idx]["nli_data"] = n_data

        return selected_records

    def _run_gpu_stages(
        self,
        cleaned_texts: List[str],
        taxonomy_name: str,
        top_k: Optional[int] = None,
        verify_nli: bool = False,
        already_cleaned: bool = True,
        rewrite: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Stage 2 (GPU): Segmentation, candidate classification, hybrid RRF, reranking, and NLI."""
        logger.info("Extracting candidates...")
        all_data = self.get_candidates_batch(
            cleaned_texts,
            already_cleaned=already_cleaned,
            rewrite=rewrite
        )
        if not all_data:
            return []

        raw_query_texts = [d[1] for d in all_data]
        unique_queries, inverse_map = np.unique(raw_query_texts, return_inverse=True)
        unique_queries_list = unique_queries.tolist()

        query_embeddings = self._encode_queries(unique_queries_list)
        return self._score_and_verify_from_embeddings(
            unique_queries=unique_queries_list,
            query_embeddings=query_embeddings,
            all_data=all_data,
            inverse_map=inverse_map,
            taxonomy_name=taxonomy_name,
            top_k=top_k,
            verify_nli=verify_nli,
        )

    def _encode_queries(self, unique_queries: List[str]) -> torch.Tensor:
        """Encodes and L2-normalizes unique candidate queries once."""
        use_cuda = "cuda" in str(self.device)
        autocast_dtype = (
            torch.bfloat16
            if (use_cuda and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        prefixed_unique = [f"{self.query_prefix}{q}" for q in unique_queries]
        with torch.inference_mode():
            q_embed = self.embedding_model.encode(
                prefixed_unique,
                convert_to_tensor=True,
                batch_size=512,
                show_progress_bar=GLOBAL_SETTINGS.get("show_progress", False),
            ).to(self.device, dtype=autocast_dtype)
            return F.normalize(q_embed, p=2, dim=1)

    def _postprocess_chunk_cpu(
        self,
        num_docs: int,
        selected_records: List[Dict[str, Any]],
        tax_name: str,
        verify_nli: bool,
        return_original: bool
    ) -> List[List[Dict[str, Any]]]:
        """Stage 3 (CPU): Aggregate, deduplicate, and sort evidence per document."""
        aggregated_by_doc: List[Dict[str, Dict[str, Any]]] = [{} for _ in range(num_docs)]

        for r in selected_records:
            if r["score"] < self.threshold:
                continue

            if verify_nli and r["nli_data"] is not None:
                if not r["nli_data"]["verified"]:
                    continue

            d_idx = r["orig_doc_idx"]
            c_id = r["code"]
            curr_score = round(r["score"], 4)
            v_score = (
                round(r["nli_data"]["entailment_prob"], 4)
                if (verify_nli and r["nli_data"] is not None)
                else None
            )

            evidence_item: Dict[str, Any] = {"score": curr_score}
            if return_original:
                evidence_item["sentence"] = r["query_sent"]
            if verify_nli:
                evidence_item["verification_score"] = v_score

            doc_store = aggregated_by_doc[d_idx]
            if c_id not in doc_store:
                doc_store[c_id] = {
                    "code": c_id,
                    "matched_text": r["text"],
                    "taxonomy": tax_name,
                    "score": curr_score,
                    "frequency": 1,
                    "evidence": [evidence_item],
                }
                if return_original:
                    doc_store[c_id]["query_sentence"] = r["query_sent"]
                if verify_nli:
                    doc_store[c_id]["verification_score"] = v_score
            else:
                doc_store[c_id]["frequency"] += 1
                doc_store[c_id]["evidence"].append(evidence_item)
                if curr_score > doc_store[c_id]["score"]:
                    doc_store[c_id]["score"] = curr_score
                    if return_original:
                        doc_store[c_id]["query_sentence"] = r["query_sent"]
                    if verify_nli:
                        doc_store[c_id]["verification_score"] = v_score

        final_results: List[List[Dict[str, Any]]] = []
        for doc_store in aggregated_by_doc:
            doc_items = list(doc_store.values())
            for item in doc_items:
                item["evidence"].sort(key=lambda x: x["score"], reverse=True)
            doc_items.sort(key=lambda x: x["score"], reverse=True)
            final_results.append(doc_items)

        return final_results

    def register_taxonomy(self, taxonomy: Taxonomy) -> None:
        """Indexes and stores a taxonomy."""
        logger.info(f"Registering taxonomy '{taxonomy.name}' ({len(taxonomy.df)} items)...")
        taxonomy.build_embeddings(
            model=self.embedding_model,
            model_name=self.embedding_model_name,
            device=self.device,
            show_progress=GLOBAL_SETTINGS.get("show_progress", False)
        )
        self._taxonomies[taxonomy.name] = taxonomy

    def get_candidates_batch(self, texts: List[str], already_cleaned: bool = False, rewrite: Optional[bool] = None,) -> List[Tuple[int, str]]:
        splitter = get_sentence_splitter(device=self.device)
        docs_segmented = splitter.split_two_pass(texts, already_cleaned=already_cleaned)

        all_data: List[Tuple[int, str]] = []
        for doc_idx, sentences in enumerate(docs_segmented):
            for s in sentences:
                all_data.append((doc_idx, s))

        if not all_data:
            return []

        raw_sentences = [p[1] for p in all_data]
        unique_sents, inverse_idx = np.unique(raw_sentences, return_inverse=True)
        num_unique = len(unique_sents)

        predictions = []
        use_cuda = "cuda" in str(self.device)
        autocast_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    
        total_batches = (num_unique + self.batch_size - 1) // self.batch_size
        pbar = progress_bar(
            range(0, num_unique, self.batch_size),
            total=total_batches,
            desc="Classifying sentences",
        )

        with torch.inference_mode():
            for b_start in pbar:
                batch_texts = unique_sents[b_start:b_start + self.batch_size].tolist()
                inputs = self.clf_tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=64,
                    return_tensors="pt"
                )

                if use_cuda:
                    inputs = {k: v.pin_memory().to(self.device, non_blocking=True) for k, v in inputs.items()}
                else:
                    inputs = inputs.to(self.device)

                with torch.autocast(device_type="cuda" if use_cuda else "cpu", dtype=autocast_dtype):
                    logits = self.clf_model(**inputs).logits
                    probs = F.softmax(logits, dim=-1)

                pos_probs = probs[:, 1].cpu().numpy()
                for p in pos_probs:
                    predictions.append({
                        "label": "LABEL_1" if p >= 0.50 else "LABEL_0",
                        "score": float(p)
                    })

        filtered: List[Tuple[int, str]] = []
        for i, (doc_idx, sent) in enumerate(all_data):
            pred = predictions[inverse_idx[i]]
            if pred["label"] in ("LABEL_1", "POSITIVE", "1") and pred["score"] >= 0.80:
                filtered.append((doc_idx, sent))

        # Post-filter rewriter
        use_rewrite = self.rewrite if rewrite is None else rewrite
        if not filtered or not use_rewrite:
            return filtered

        unique_filtered = list(dict.fromkeys(sent for _, sent in filtered))
        raw_to_norms: Dict[str, List[str]] = {}
        missed_ram: List[str] = []

        for s in unique_filtered:
            cached = self._rewrite_cache.get(s)
            if cached is not None:
                raw_to_norms[s] = cached
            else:
                missed_ram.append(s)

        if missed_ram and self._disk_cache is not None:
            disk_hits = self._disk_cache.get_rewrites(missed_ram)
            if disk_hits:
                raw_to_norms.update(disk_hits)
                for k, v in disk_hits.items():
                    if len(self._rewrite_cache) < self._max_cache_size:
                        self._rewrite_cache[k] = v
            missed_gpu = [s for s in missed_ram if s not in disk_hits]
        else:
            missed_gpu = missed_ram

        if missed_gpu:
            if self.skill_pipeline is None:
                self.skill_pipeline = SkillPipeline(
                    config=self.skill_pipeline_config,
                    device=self.device,
                    hf_token=self.hf_token
                )

            logger.info(
                f"[Rewrite] {len(missed_gpu)} uncached | "
                f"{len(unique_filtered) - len(missed_gpu)} cache hits"
            )
            pipeline_results = self.skill_pipeline.process_batch(
                missed_gpu,
                show_progress=GLOBAL_SETTINGS.get("show_progress", False),
            )
            new_rewrites: Dict[str, List[str]] = {
                orig: res.normalized_skills
                for orig, res in zip(missed_gpu, pipeline_results)
            }
            raw_to_norms.update(new_rewrites)
            for k, v in new_rewrites.items():
                if len(self._rewrite_cache) < self._max_cache_size:
                    self._rewrite_cache[k] = v
            if self._disk_cache is not None:
                self._disk_cache.put_rewrites(new_rewrites)
        else:
            logger.info(f"[Rewrite] 100% cache hit ({len(unique_filtered)} sentences)")

        # Keep both original statement and all distinct normalized atomic skills per doc
        expanded: List[Tuple[int, str]] = []
        seen_per_doc = set()
        for doc_idx, orig_sent in filtered:
            orig_key = (doc_idx, orig_sent.lower())
            if orig_key not in seen_per_doc:
                seen_per_doc.add(orig_key)
                expanded.append((doc_idx, orig_sent))

            for norm_sent in raw_to_norms.get(orig_sent, []):
                valid = filter_valid_sentence(norm_sent, min_words=2, max_words=48)
                if valid:
                    norm_key = (doc_idx, valid.lower())
                    if norm_key not in seen_per_doc:
                        seen_per_doc.add(norm_key)
                        expanded.append((doc_idx, valid))

        return expanded

    def _score_nli_entailment(
        self,
        pairs: List[Dict[str, Any]],
        tax: Taxonomy,
        batch_size: int = 1024,
        min_nli_margin: float = 0.05,
        min_entail_prob: float = 0.50,
        max_contradiction_prob: float = 0.15
    ) -> List[Dict[str, Any]]:
        """Runs NLI verification: premise (query/sentence), hypothesis (templated task)."""
        if not pairs or not self.nli_model:
            return []

        results: List[Optional[Dict[str, Any]]] = [None] * len(pairs)
        ram_missed_positions: List[int] = []

        # Check RAM cache
        for pos, p in enumerate(pairs):
            premise = p["query_sent"]
            t_idx = int(p["tax_idx"])
            cached = self._nli_cache.get((tax.name, premise, t_idx))
            if cached is not None:
                results[pos] = cached
            else:
                ram_missed_positions.append(pos)

        # Check disk cache
        disk_hits: Dict[Tuple[str, int], Dict[str, Any]] = {}
        if ram_missed_positions and self._disk_cache is not None:
            wanted_keys = [
                (pairs[pos]["query_sent"], int(pairs[pos]["tax_idx"]))
                for pos in ram_missed_positions
            ]
            disk_hits = self._disk_cache.get_nli(tax.name, wanted_keys)

        uncached_positions: List[int] = []
        unique_pairs, inverse_indices = [], []
        pair_to_idx = {}

        for pos in ram_missed_positions:
            p = pairs[pos]
            premise = p["query_sent"]
            t_idx = int(p["tax_idx"])
            cache_key = (tax.name, premise, t_idx)

            hit = disk_hits.get((premise, t_idx))
            if hit is not None:
                results[pos] = hit
                if len(self._nli_cache) < self._max_cache_size:
                    self._nli_cache[cache_key] = hit
                continue

            hypothesis = tax.nli_hypotheses[t_idx]
            pair = (premise, hypothesis)
            if pair not in pair_to_idx:
                pair_to_idx[pair] = len(unique_pairs)
                unique_pairs.append((pair, cache_key))
            inverse_indices.append(pair_to_idx[pair])
            uncached_positions.append(pos)

        if not uncached_positions:
            return results

        premises = [item[0][0] for item in unique_pairs]
        hypotheses = [item[0][1] for item in unique_pairs]
        num_unique = len(unique_pairs)

        lengths = [len(p) + len(h) for p, h in zip(premises, hypotheses)]
        sort_order = np.argsort(lengths)
        sorted_premises = [premises[i] for i in sort_order]
        sorted_hypotheses = [hypotheses[i] for i in sort_order]

        unique_results = [None] * num_unique
        use_cuda = "cuda" in str(self.device)
        autocast_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16

        pbar = progress_bar(
            range(0, num_unique, batch_size),
            desc="NLI Verification",
            total=(num_unique + batch_size - 1) // batch_size
        )

        for i in pbar:
            b_prem = sorted_premises[i:i + batch_size]
            b_hypo = sorted_hypotheses[i:i + batch_size]

            encoded = self.nli_tokenizer(
                b_prem,
                b_hypo,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )

            if use_cuda:
                encoded = {k: v.pin_memory().to(self.device, non_blocking=True) for k, v in encoded.items()}
            else:
                encoded = encoded.to(self.device)

            with torch.inference_mode():
                with torch.autocast(device_type="cuda" if use_cuda else "cpu", dtype=autocast_dtype, enabled=use_cuda):
                    logits = self.nli_model(**encoded).logits
                    probs = F.softmax(logits, dim=-1)
                
                p_entail = probs[:, self.entail_idx].cpu().to(torch.float32).numpy()
                p_neutral = probs[:, self.neutral_idx].cpu().to(torch.float32).numpy()
                p_contra = probs[:, self.contra_idx].cpu().to(torch.float32).numpy()

            for idx_in_batch, (pe, pn, pc) in enumerate(zip(p_entail, p_neutral, p_contra)):
                orig_sorted_idx = i + idx_in_batch
                orig_unique_idx = sort_order[orig_sorted_idx]
                not_contradiction = (pc <= max_contradiction_prob)

                has_entailment_signal = (
                    (pe >= min_entail_prob and pe > pc * 3.0) or
                    (pe >= min_entail_prob - 0.10 and (pe - pn) >= -min_nli_margin)
                )

                is_verified = bool(not_contradiction and has_entailment_signal)

                unique_results[orig_unique_idx] = {
                    "entailment_prob": round(float(pe), 4),
                    "neutral_prob": round(float(pn), 4),
                    "contradiction_prob": round(float(pc), 4),
                    "margin": round(float(pe - pn), 4),
                    "verified": is_verified
                }

        new_disk_nli: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for (_, cache_key), res in zip(unique_pairs, unique_results):
            if len(self._nli_cache) < self._max_cache_size:
                self._nli_cache[cache_key] = res
            new_disk_nli[(cache_key[1], cache_key[2])] = res

        if self._disk_cache is not None and new_disk_nli:
            self._disk_cache.put_nli(tax.name, new_disk_nli)

        for pos, u_idx in zip(uncached_positions, inverse_indices):
            results[pos] = unique_results[u_idx]

        return results

    @staticmethod
    def _find_adaptive_elbow(
        scores: List[float],
        min_score_floor: float = 0.35,
        min_drop_ratio: float = 0.08,
        high_confidence_retention: float = 0.80
    ) -> int:
        """
        Detects the separation boundary between valid multi-matches and noise.
        - Retains all candidates scoring above `high_confidence_retention`.
        - Prunes candidates below `min_score_floor`.
        - Locates the largest drop weighted by absolute score level.
        """
        if not scores:
            return 0
        if scores[0] < min_score_floor:
            return 0
        if len(scores) == 1:
            return 1 if scores[0] >= min_score_floor else 0

        scores_arr = np.array(scores, dtype=np.float32)
        valid_indices = np.where(scores_arr >= min_score_floor)[0]
        if len(valid_indices) == 0:
            return 0

        num_valid = len(valid_indices)
        if num_valid == 1:
            return 1
        
        active_scores = scores_arr[valid_indices]

        drops = -np.diff(active_scores)
        weighted_drops = drops * (active_scores[:-1] ** 1.5)
        best_drop_idx = int(np.argmax(weighted_drops))

        if drops[best_drop_idx] >= min_drop_ratio:
            cutoff = best_drop_idx + 1
        else:
            cutoff = num_valid

        high_conf_count = int(np.sum(active_scores >= high_confidence_retention))
        final_cutoff = max(cutoff, high_conf_count)

        return min(final_cutoff, len(scores))

    def match_batch(
        self,
        texts: List[str],
        taxonomy_name: str,
        top_k: Optional[int] = None,
        verify_nli: bool = False,
        return_original: bool = False
    ) -> List[List[Dict[str, Any]]]:
        if taxonomy_name not in self._taxonomies:
            raise KeyError(f"Taxonomy '{taxonomy_name}' is not registered. Registered: {list(self._taxonomies.keys())}")

        if not texts:
            return []

        cleaned_texts = self._prep_chunk_cpu(texts)
        selected_records = self._run_gpu_stages(
            cleaned_texts=cleaned_texts,
            taxonomy_name=taxonomy_name,
            top_k=top_k,
            verify_nli=verify_nli,
            already_cleaned=True
        )
        logger.info("Aggregating results...")
        return self._postprocess_chunk_cpu(
            num_docs=len(texts),
            selected_records=selected_records,
            tax_name=taxonomy_name,
            verify_nli=verify_nli,
            return_original=return_original
        )

    def match_dataset(
        self,
        texts: List[str],
        taxonomy_name: str,
        doc_chunk_size: int = 1000,
        top_k: Optional[int] = None,
        verify_nli: bool = False,
        return_original: bool = False
    ) -> Generator[List[Dict[str, Any]], None, None]:
        """
        Asynchronous multi-stage streaming runner.
        Overlaps CPU preprocessing and postprocessing with GPU inference.
        """
        if taxonomy_name not in self._taxonomies:
            raise KeyError(f"Taxonomy '{taxonomy_name}' is not registered.")

        total_docs = len(texts)
        if total_docs == 0:
            return

        prep_queue: queue.Queue = queue.Queue(maxsize=2)
        post_queue: queue.Queue = queue.Queue(maxsize=2)
        stop_event = threading.Event()
        errors: List[BaseException] = []

        _SENTINEL = object()

        # Worker 1 (CPU): Cleans and prepares upcoming document chunks
        def cpu_producer():
            try:
                for start_idx in range(0, total_docs, doc_chunk_size):
                    if stop_event.is_set():
                        break
                    chunk_texts = texts[start_idx : start_idx + doc_chunk_size]
                    cleaned_chunk = self._prep_chunk_cpu(chunk_texts)
                    prep_queue.put((len(chunk_texts), cleaned_chunk))
            except BaseException as e:
                errors.append(e)
                stop_event.set()
            finally:
                prep_queue.put(_SENTINEL)

        # Worker 2 (GPU)
        def gpu_worker():
            try:
                while not stop_event.is_set():
                    item = prep_queue.get()
                    if item is _SENTINEL:
                        break
                    num_docs, cleaned_chunk = item
                    selected_records = self._run_gpu_stages(
                        cleaned_texts=cleaned_chunk,
                        taxonomy_name=taxonomy_name,
                        top_k=top_k,
                        verify_nli=verify_nli
                    )
                    post_queue.put((num_docs, selected_records))
            except BaseException as e:
                errors.append(e)
                stop_event.set()
            finally:
                post_queue.put(_SENTINEL)

        t_prep = threading.Thread(target=cpu_producer, name="jaat-cpu-prep", daemon=True)
        t_gpu = threading.Thread(target=gpu_worker, name="jaat-gpu-infer", daemon=True)
        t_prep.start()
        t_gpu.start()

        try:
            # Main Thread (CPU): Aggregates results
            while True:
                item = post_queue.get()
                if item is _SENTINEL:
                    break
                num_docs, selected_records = item
                chunk_results = self._postprocess_chunk_cpu(
                    num_docs=num_docs,
                    selected_records=selected_records,
                    tax_name=taxonomy_name,
                    verify_nli=verify_nli,
                    return_original=return_original
                )
                for doc_result in chunk_results:
                    yield doc_result
        finally:
            stop_event.set()
            t_prep.join(timeout=2.0)
            t_gpu.join(timeout=2.0)
            if errors:
                raise errors[0]

    def match_taxonomies_batch(
        self,
        texts: List[str],
        taxonomy_names: List[str] = ("tasks", "skills", "ai"),
        top_k: Optional[int] = None,
        verify_nli: bool = True,
        already_cleaned: bool = False,
        rewrite: Optional[bool] = None,
        return_original: bool = False,
    ) -> Dict[str, List[List[Dict[str, Any]]]]:
        """
        Runs redundant processes (sentence segmentation, classification, canonicalization, encoding) 
        once for the batch, then matches every requested taxonomy in sequence.

        Returns:
            Dict mapping taxonomy_name -> List[List[match_dict]] aligned with `texts`.
        """
        n_docs = len(texts)
        results_by_tax: Dict[str, List[List[Dict[str, Any]]]] = {
            tax: [[] for _ in range(n_docs)] for tax in taxonomy_names
        }
        if n_docs == 0 or not taxonomy_names:
            return results_by_tax

        cleaned_texts = texts if already_cleaned else self._prep_chunk_cpu(texts)
        all_data = self.get_candidates_batch(
            cleaned_texts,
            already_cleaned=True,
            rewrite=rewrite
        )
        if not all_data:
            return results_by_tax

        raw_query_texts = [d[1] for d in all_data]
        unique_queries, inverse_map = np.unique(raw_query_texts, return_inverse=True)
        unique_queries_list = unique_queries.tolist()

        query_embeddings = self._encode_queries(unique_queries_list)

        for tax_name in taxonomy_names:
            selected_records = self._score_and_verify_from_embeddings(
                unique_queries=unique_queries_list,
                query_embeddings=query_embeddings,
                all_data=all_data,
                inverse_map=inverse_map,
                taxonomy_name=tax_name,
                top_k=top_k,
                verify_nli=verify_nli,
            )
            results_by_tax[tax_name] = self._postprocess_chunk_cpu(
                num_docs=n_docs,
                selected_records=selected_records,
                tax_name=tax_name,
                verify_nli=verify_nli,
                return_original=return_original,
            )

        del query_embeddings
        return results_by_tax

    def match(
        self,
        text: str,
        taxonomy_name: str,
        top_k: Optional[int] = None,
        verify_nli: bool = False,
        return_original: bool = False
    ) -> List[Dict[str, Any]]:
        return self.match_batch(
            [text],
            taxonomy_name=taxonomy_name,
            top_k=top_k,
            verify_nli=verify_nli,
            return_original=return_original
        )[0]