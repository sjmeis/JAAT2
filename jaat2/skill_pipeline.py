from __future__ import annotations
from dataclasses import dataclass, field
import gc
import logging
from pathlib import Path
import re
import sys
from typing import Any, List, Optional, Set, Tuple

import ctranslate2
from huggingface_hub import snapshot_download
import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer

@dataclass
class SkillPipelineConfig:
    """Configuration for the multi-stage SkillPipeline (Router -> Splitter -> Normalizer)."""

    skill_normalization_enabled: bool = True
    skill_splitting_enabled: bool = True
    skill_router_joblib_path: str = str(Path(__file__).resolve().parent / "data" / "multi_skill_router.joblib")
    skill_splitter_model: str = "sjmeis/skill-splitter-large-v1-ct2"
    skill_normalizer_model: str = "sjmeis/skill-rewriter-large-v1-ct2"

    split_prefix: str = "split skills: "
    normalize_prefix: str = "normalize skill statement: "
    split_delimiter: str = " | "

    norm_router_batch_size: int = 4096
    norm_compute_type: Optional[str] = None  # None -> auto ("int8_float16" on CUDA, "int8" on CPU)
    norm_max_batch_tokens: int = 32768
    splitter_beam_size: int = 1
    normalizer_beam_size: int = 1
    splitter_max_source_len: int = 128
    splitter_max_target_len: int = 160
    normalizer_max_source_len: int = 96
    normalizer_max_target_len: int = 48
    no_repeat_ngram_size: int = 3
    norm_inter_threads: int = 1
    norm_intra_threads: int = 0

    router_threshold: float = 0.30
    router_min_words: int = 10
    router_max_words: int = 75
    max_split_word_expansion: float = 1.45
    sibling_jaccard_dedup_thresh: float = 0.75
    short_input_word_limit: int = 4
    max_norm_word_expansion: int = 2
    strip_trailing_punctuation: bool = True
    capitalize_first: bool = True

logger = logging.getLogger(__name__)
class StructuralStatsExtractor(BaseEstimator, TransformerMixin):
    """Extracts explicit length and punctuation/clause-density features for the binary router."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        feats = []
        for s in X:
            words = s.split()
            n_words = len(words)
            n_commas = s.count(",")
            n_semis = s.count(";")
            n_colons = s.count(":")
            n_ands = sum(
                1 for w in words if w.lower() in {"and", "while", "including", "plus"}
            )
            clause_density = (n_commas + n_semis * 2 + n_ands) / max(n_words, 1)
            feats.append([n_words, n_commas, n_semis, n_colons, n_ands, clause_density])
        return np.array(feats, dtype=np.float32)

@dataclass
class AtomicSkillOutput:
    """Single normalized skill extracted from a parent statement."""
    split_chunk: str
    normalized_text: str
    norm_status: str  # "normalized" | "unchanged" | "fallback_short_expansion" | "fallback_length_expansion" | "fallback_empty"

@dataclass
class PipelineResult:
    """Full end-to-end trace for a single input statement."""
    raw_text: str
    cleaned_input: str
    router_prob: float
    split_status: str  # "split" | "routed_atomic" | "router_skipped" | "fallback_expansion" | "disabled"
    skills: List[AtomicSkillOutput] = field(default_factory=list)

    @property
    def normalized_skills(self) -> List[str]:
        return [s.normalized_text for s in self.skills]

def _resolve_ct2_model_dir(model_id_or_path: str, hf_token: Optional[str] = None) -> str:
    """Resolves a local directory or downloads a Hugging Face repo snapshot for CTranslate2."""
    p = Path(model_id_or_path)
    if p.exists():
        return str(p)
    logger.info(f"Resolving CTranslate2 model snapshot from Hugging Face Hub: {model_id_or_path}")
    return snapshot_download(repo_id=model_id_or_path, token=hf_token)

def _load_router_artifact(joblib_path: str | Path) -> Any:
    """Loads the scikit-learn router pipeline safely even if pickled under __main__."""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "StructuralStatsExtractor"):
        main_mod.StructuralStatsExtractor = StructuralStatsExtractor
    artifact = joblib.load(joblib_path)
    return artifact["pipeline"] if isinstance(artifact, dict) else artifact

class SkillPipeline:
    """
    Job/skill decomposition and normalization pipeline:
      1. Cleans bullets/whitespace and filters standalone job titles.
      2. Routes compound candidates via TF-IDF + StructuralStats Logistic Regression (with calibrated threshold).
      3. Decomposes compound statements into atomic clauses using CTranslate2 fine-tuned Flan
         with expansion and sibling-Jaccard deduplication guards.
      4. Flattens all resulting atomic items into a single token-packed CTranslate2 Flan-T5-Large
         normalizer (rewrite) batch, enforces length/hallucination guardrails, and reassembles per parent.
    """

    BULLET_PREFIX_RE = re.compile(r"^[\s\-\+\*\•\·\▪\►]+")
    WHITESPACE_RE = re.compile(r"\s+")
    TOKEN_RE = re.compile(r"\b\w+\b")

    def __init__(self, config: SkillPipelineConfig, device: str = "cuda", hf_token: Optional[str] = None,):
        self.config = config
        self.hf_token = hf_token

        requested_device = (device or "cuda").lower()
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable, falling back to CPU.")
            self.device = "cpu"
        else:
            self.device = "cuda" if requested_device.startswith("cuda") else "cpu"

        self.compute_type = config.norm_compute_type or (
            "int8_float16" if self.device == "cuda" else "int8"
        )

        # Load Binary Router and CT2 Splitter
        if config.skill_splitting_enabled:
            logger.info(f"Loading skill router pipeline from {config.skill_router_joblib_path}...")
            self.router_pipeline = _load_router_artifact(config.skill_router_joblib_path)

            split_dir = _resolve_ct2_model_dir(config.skill_splitter_model, self.hf_token)
            logger.info(f"Loading CTranslate2 skill splitter ({split_dir}) on {self.device} [{self.compute_type}]...")
            self.splitter_tokenizer = AutoTokenizer.from_pretrained(split_dir)
            self.splitter_translator: Optional[ctranslate2.Translator] = ctranslate2.Translator(
                split_dir,
                device=self.device,
                compute_type=self.compute_type,
                inter_threads=config.norm_inter_threads,
                intra_threads=config.norm_intra_threads,
            )
        else:
            self.router_pipeline = None
            self.splitter_tokenizer = None
            self.splitter_translator = None

        # Load CT2 Skill Rewriter / Normalizer
        norm_dir = _resolve_ct2_model_dir(config.skill_normalizer_model, self.hf_token)
        logger.info(f"Loading CTranslate2 skill normalizer ({norm_dir}) on {self.device} [{self.compute_type}]...")
        self.normalizer_tokenizer = AutoTokenizer.from_pretrained(norm_dir)
        self.normalizer_translator: Optional[ctranslate2.Translator] = ctranslate2.Translator(
            norm_dir,
            device=self.device,
            compute_type=self.compute_type,
            inter_threads=config.norm_inter_threads,
            intra_threads=config.norm_intra_threads,
        )

    def offload(self) -> None:
        self.splitter_translator = None
        self.normalizer_translator = None
        self.router_pipeline = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @classmethod
    def clean_input(cls, text: str) -> str:
        if not text:
            return ""
        cleaned = cls.BULLET_PREFIX_RE.sub("", str(text)).strip()
        return cls.WHITESPACE_RE.sub(" ", cleaned)

    @classmethod
    def _token_set(cls, text: str) -> Set[str]:
        return set(cls.TOKEN_RE.findall(text.lower()))

    @classmethod
    def _jaccard(cls, set_a: Set[str], set_b: Set[str]) -> float:
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    def _format_canonical(self, text: str) -> str:
        out = text.strip()
        if self.config.strip_trailing_punctuation:
            out = out.rstrip(".,;: ")
        if out and self.config.capitalize_first:
            out = out[0].upper() + out[1:]
        return out

    def _postprocess_split(
        self, cleaned_in: str, raw_split_output: str
    ) -> Tuple[List[str], str]:
        """
        Parses delimited splitter output, deduplicates near-identical siblings, and enforces the total word-expansion cap.
        """
        raw_items = [
            self._format_canonical(item)
            for item in raw_split_output.split(self.config.split_delimiter)
            if len(item.strip().split()) >= 2
        ]

        if not raw_items:
            return [cleaned_in], "routed_atomic"

        # Deduplicate near-identical split siblings (Jaccard > 0.75)
        deduped_items: List[str] = []
        seen_token_sets: List[Set[str]] = []
        for item in raw_items:
            t_set = self._token_set(item)
            if any(
                self._jaccard(t_set, prev) > self.config.sibling_jaccard_dedup_thresh
                for prev in seen_token_sets
            ):
                continue
            deduped_items.append(item)
            seen_token_sets.append(t_set)

        if len(deduped_items) <= 1:
            single = deduped_items[0] if deduped_items else cleaned_in
            return [single], "routed_atomic"

        # Word-expansion guard (prevents cloning short noun lists into repetitive sentences)
        in_words = len(cleaned_in.split())
        total_split_words = sum(len(item.split()) for item in deduped_items)
        if total_split_words > in_words * self.config.max_split_word_expansion:
            return [cleaned_in], "fallback_expansion"

        return deduped_items, "split"

    def _apply_normalizer_guardrails(
        self, chunk_in: str, raw_pred: str
    ) -> Tuple[str, str]:
        if not chunk_in:
            return "", "fallback_empty"

        if not raw_pred or len(raw_pred.split()) < 2:
            return self._format_canonical(chunk_in), "fallback_empty"

        in_words = len(chunk_in.split())
        pred_words = len(raw_pred.split())

        # Short inputs (<= 4 words) should not expand with guessed objects
        if in_words <= self.config.short_input_word_limit and pred_words > in_words:
            return self._format_canonical(chunk_in), "fallback_short_expansion"

        # Generalization should compress or preserve length
        if pred_words > in_words + self.config.max_norm_word_expansion:
            return self._format_canonical(chunk_in), "fallback_length_expansion"

        final_text = self._format_canonical(raw_pred)
        if final_text.lower() == chunk_in.rstrip(".").lower():
            return final_text, "unchanged"
        return final_text, "normalized"

    def _run_ct2(
        self,
        translator: ctranslate2.Translator,
        tokenizer: AutoTokenizer,
        texts: List[str],
        prefix: str,
        max_source_len: int,
        max_target_len: int,
        beam_size: int,
        desc: str = "CTranslate2 inference",
        show_progress: bool = True
    ) -> List[str]:
        prefixed = [prefix + t for t in texts]
        batch_enc = tokenizer(
            prefixed,
            truncation=True,
            max_length=max_source_len,
            add_special_tokens=True,
        )

        if getattr(batch_enc, "encodings", None):
            source_tokens = [enc.tokens for enc in batch_enc.encodings]
        else:
            source_tokens = [tokenizer.convert_ids_to_tokens(ids) for ids in batch_enc["input_ids"]]

        # Length sort
        n = len(source_tokens)
        order = sorted(range(n), key=lambda i: len(source_tokens[i]))
        sorted_tokens = [source_tokens[i] for i in order]

        super_batch_tokens = max(self.config.norm_max_batch_tokens * 8, 131_072)
        sorted_decoded: List[str] = []

        pbar = tqdm(
            total=n,
            desc=desc,
            unit="stmt",
            disable=not show_progress,
        )
        try:
            idx = 0
            while idx < n:
                end_idx = idx
                tok_acc = 0
                while end_idx < n:
                    t_len = len(sorted_tokens[end_idx])
                    if end_idx > idx and (tok_acc + t_len) > super_batch_tokens:
                        break
                    tok_acc += t_len
                    end_idx += 1

                chunk_tokens = sorted_tokens[idx:end_idx]
                outputs = translator.translate_batch(
                    chunk_tokens,
                    batch_type="tokens",
                    max_batch_size=self.config.norm_max_batch_tokens,
                    beam_size=beam_size,
                    max_decoding_length=max_target_len,
                    no_repeat_ngram_size=self.config.no_repeat_ngram_size,
                    return_scores=False
                )
                hyp_ids = [tokenizer.convert_tokens_to_ids(r.hypotheses[0]) for r in outputs]
                sorted_decoded.extend(
                    s.strip() for s in tokenizer.batch_decode(hyp_ids, skip_special_tokens=True)
                )
                pbar.update(end_idx - idx)
                idx = end_idx
        finally:
            pbar.close()

        # Restore
        restored = [""] * n
        for orig_idx, pred in zip(order, sorted_decoded, strict=True):
            restored[orig_idx] = pred
        return restored

    def process_batch(self, texts: List[str], show_progress: bool = True) -> List[PipelineResult]:
        """
        Runs the full Router -> Splitter -> Normalizer pipeline over a batch of raw texts.
        """
        if not texts:
            return []

        n = len(texts)
        cleaned_inputs = [self.clean_input(t) for t in texts]
        router_probs = np.zeros(n, dtype=np.float32)
        split_statuses = ["router_skipped"] * n
        chunks_per_row: List[List[str]] = [[] for _ in range(n)]

        # Identify eligible candidates for the binary router
        router_candidate_indices: List[int] = []
        router_candidate_texts: List[str] = []

        for i, cleaned in enumerate(cleaned_inputs):
            if not cleaned:
                split_statuses[i] = "empty"
                chunks_per_row[i] = []
                continue

            if not self.config.skill_splitting_enabled:
                split_statuses[i] = "disabled"
                chunks_per_row[i] = [cleaned]
                continue

            n_words = len(cleaned.split())
            if self.config.router_min_words <= n_words <= self.config.router_max_words:
                router_candidate_indices.append(i)
                router_candidate_texts.append(cleaned)
            else:
                split_statuses[i] = "router_skipped"
                chunks_per_row[i] = [cleaned]

        # Score eligible rows with TF-IDF + StructuralStats router
        to_split_indices: List[int] = []
        to_split_texts: List[str] = []

        if router_candidate_texts and self.router_pipeline is not None:
            router_batch_size = getattr(self.config, "norm_router_batch_size", 4096)
            all_probs = np.empty(len(router_candidate_texts), dtype=np.float32)

            pbar = tqdm(
                total=len(router_candidate_texts),
                desc="Routing skills",
                unit="stmt",
                disable=not show_progress
            )
            try:
                for start in range(0, len(router_candidate_texts), router_batch_size):
                    end = min(start + router_batch_size, len(router_candidate_texts))
                    batch_texts = router_candidate_texts[start:end]
                    all_probs[start:end] = self.router_pipeline.predict_proba(batch_texts)[:, 1]
                    pbar.update(end - start)
            finally:
                pbar.close()

            for orig_idx, text_val, prob in zip(
                router_candidate_indices, router_candidate_texts, all_probs, strict=True
            ):
                router_probs[orig_idx] = float(prob)
                if prob >= self.config.router_threshold:
                    to_split_indices.append(orig_idx)
                    to_split_texts.append(text_val)
                else:
                    split_statuses[orig_idx] = "router_skipped"
                    chunks_per_row[orig_idx] = [text_val]

        logger.info(
            f"{len(to_split_texts):,}/{n:,} statements routed to splitter "
            f"({len(router_candidate_texts):,} scored by router)."
        )

        # Run splitter only on routed compound sentences
        if to_split_texts and self.splitter_translator is not None:
            raw_splits = self._run_ct2(
                translator=self.splitter_translator,
                tokenizer=self.splitter_tokenizer,
                texts=to_split_texts,
                prefix=self.config.split_prefix,
                max_source_len=self.config.splitter_max_source_len,
                max_target_len=self.config.splitter_max_target_len,
                beam_size=self.config.splitter_beam_size,
                desc="Splitting compound skills",
                show_progress=show_progress
            )
            for orig_idx, cleaned_in, raw_split in zip(
                to_split_indices, to_split_texts, raw_splits, strict=True
            ):
                atomic_list, st = self._postprocess_split(cleaned_in, raw_split)
                chunks_per_row[orig_idx] = atomic_list
                split_statuses[orig_idx] = st

        # Flatten all atomic chunks across all rows for rewriting
        flat_parent_idx: List[int] = []
        flat_chunks: List[str] = []

        for i, chunks in enumerate(chunks_per_row):
            if split_statuses[i] == "empty":
                continue
            for ch in chunks:
                flat_parent_idx.append(i)
                flat_chunks.append(ch)

        unique_flat_chunks = list(dict.fromkeys(flat_chunks))
        logger.info(
            f"Running CTranslate2 skill normalizer over {len(unique_flat_chunks):,} unique "
            f"atomic items (from {len(flat_chunks):,} total)..."
        )

        flat_norm_outputs: List[AtomicSkillOutput] = []
        if unique_flat_chunks:
            unique_raw_norms = self._run_ct2(
                translator=self.normalizer_translator,
                tokenizer=self.normalizer_tokenizer,
                texts=unique_flat_chunks,
                prefix=self.config.normalize_prefix,
                max_source_len=self.config.normalizer_max_source_len,
                max_target_len=self.config.normalizer_max_target_len,
                beam_size=self.config.normalizer_beam_size,
                desc="Normalizing atomic skills",
                show_progress=show_progress,
            )
            chunk_to_norm = dict(zip(unique_flat_chunks, unique_raw_norms))

            for ch_in in flat_chunks:
                raw_norm = chunk_to_norm[ch_in]
                final_norm, norm_st = self._apply_normalizer_guardrails(ch_in, raw_norm)
                flat_norm_outputs.append(
                    AtomicSkillOutput(
                        split_chunk=ch_in,
                        normalized_text=final_norm,
                        norm_status=norm_st,
                    )
                )

        # Reassemble results per parent statement (deduplicating identical normalized outputs per parent)
        grouped_skills: List[List[AtomicSkillOutput]] = [[] for _ in range(n)]
        seen_norms_per_parent: List[Set[str]] = [set() for _ in range(n)]

        for parent_i, skill_out in zip(flat_parent_idx, flat_norm_outputs, strict=True):
            key = skill_out.normalized_text.lower()
            if key and key not in seen_norms_per_parent[parent_i]:
                seen_norms_per_parent[parent_i].add(key)
                grouped_skills[parent_i].append(skill_out)

        results = [
            PipelineResult(
                raw_text=texts[i],
                cleaned_input=cleaned_inputs[i],
                router_prob=float(router_probs[i]),
                split_status=split_statuses[i],
                skills=grouped_skills[i],
            )
            for i in range(n)
        ]

        logger.info("Skill normalization complete.")

        return results