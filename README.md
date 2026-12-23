<div align="center">
  <img src="https://github.com/sjmeis/JAAT2/blob/main/public/logo.png?raw=true" alt="JAAT" width="200"/>

  # Job Ad Analysis Toolkit (JAATv2)

  [![PyPI version](https://img.shields.io/pypi/v/jaat2.svg)](https://pypi.org/project/jaat2/)
  [![License](https://img.shields.io/github/license/sjmeis/JAAT2.svg)](https://github.com/sjmeis/JAAT2/blob/main/LICENSE)

</div>

JAAT is an NLP-powered pipeline for aligning job posting texts (and similar) to standardized taxonomies such as O*NET and ESCO, as well as custom taxonomies describing compentencies. This newest v2 version improves our original [JAAT](https://github.com/Job-Ad-Research-at-QSB-LUC/JAAT) pipeline with some more advanced matching techniques!

---

## Installation

```bash
pip install jaat2
```

Note: for quicker processing (on GPU), we recommend `flash-attn` to be installed, even though it is not a strict requirement.

## Usage
### Single Document Matching
Use `JAAT` to match a single document to any of our default taxonomies:

```python
from jaat2 import Match

matcher = Match(
    threshold=0.70,
    verify_nli=True
)

results = matcher.match(
    text=job_description,
    taxonomy_name="tasks",
    top_k=None, # or set a strict limit
    verify_nli=True
)
```

### Batch Processing
For processing larger corpora, use our optimized batch matcher:

```python
for doc_result in matcher.match_dataset(
    texts=documents,
    taxonomy_name="skills",
    doc_chunk_size=1000,
    verify_nli=True
):
  # Process document-level matches
  pass
```

## Pipeline Overview
This newest version of JAAT expands upon the older one by adding steps both to ensure match accuracy, but also to recognize where multiple standard matches might be applicable.

```
Input Text
   │
   ▼
[1] Two-Pass Segmentation (SaT / wtpsplit)
   │  └── Deconstructs text into clauses
   ▼
[2] Clause Classification + Optional Rewriting
   │  └── Discards non-target candidates and optionally normalizes positive candidates into canonical form
   ▼
[3] Hybrid Retrieval (BM25 + Embeddings)
   │  └── Reciprocal Rank Fusion (RRF) over Top-K candidate pool
   ▼
[4] Pre-Pruning & Cross-Encoder Reranker
   │  └── Evaluates high-probability pairs using cross-attention reranking
   ▼
[5] NLI Verification
   │  └── Eliminates remaining weak matches
   ▼
Aggregated Taxonomy Matches and Corresponding Evidence
```

## Built-in Taxonomies

By default, the package includes four taxonomies for matching:

|Taxonomy|Source             |Description                                                  |
|--------|-------------------|-------------------------------------------------------------|
|tasks   |O*NET Task / DWA   |Task statements from O*NET                                   |
|skills  |ESCO Skills        |European skill framework                                     |
|ai      |AI Task Taxonomy   |Specialized classification of AI/ML task statements          |
|title   |O*NET              |Standardized occupational titles                             |

You can also register a custom taxonomy via:

```python
import pandas as pd
from jaat2.taxonomy import Taxonomy

df = pd.DataFrame({
    "code": ["ENG-01", "ENG-02"],
    "description": [
        "Provision cloud infrastructure using Terraform and AWS.",
        "Configure automated CI/CD pipelines in GitHub Actions."
    ]
})

custom_tax = Taxonomy(
    name="devops_skills",
    data_source=df,
    id_column="code",
    text_column="description",
    cross_encoder_template="DevOps task: {text}.",
    nli_template="The candidate directly implements {text}."
)

matcher.register_taxonomy(custom_tax)
```

## Skill Normalization Pipeline

By default, `Match` runs an optional multi-stage skill normalization pipeline on candidate skill statements. `JAAT2` retains both the original extracted clause and its normalized atomic skills.

The pipeline executes in three stages:
1. **Binary Router (`joblib` Logistic Regression):** Filters candidate clauses using TF-IDF and structural features to identify compound statements.
2. **Compound Skill Splitter:** Decomposes compound statements into atomic skill clauses.
3. **Canonical Normalizer:** Rewrites atomic clauses into canonical skill statements.

### Usage

The pipeline is enabled by default (`rewrite=True`). You can disable it globally at initialization, override it per call, or customize its settings via `SkillPipelineConfig`:

```python
from jaat2.match import Match
from jaat2.skill_pipeline import SkillPipelineConfig

matcher = Match()

# Disable globally
matcher_fast = Match(rewrite=False)

# Overwrite per call
results = matcher.match_taxonomies_batch(
    texts,
    taxonomy_names=["tasks", "skills", "ai"],
    rewrite=False
)

# Customize normalization
config = SkillPipelineConfig(
    skill_splitting_enabled=True,
    router_threshold=0.30,
    ...
)
matcher_custom = Match(rewrite=True, skill_pipeline_config=config)

## License
`jaat2` is licensed under an Apache-2.0 license. NOTE: as this new and improved version is still in beta, some of the default underlying models are still private on Hugging Face. If you want to test out the beta, let us know and we can provide an access key! Thanks for stopping by.