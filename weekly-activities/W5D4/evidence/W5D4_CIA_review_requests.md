# W5D4 - CIA Full Stack Mentor Mode Review Requests

> **Status:** Genuine CIA portal interactions **Pending**. Do not mark complete until two genuine portal interactions occur.

## Interaction 1 - Semantic Search Service & Filtering Extensions
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `weekly-activities/W5D4/src/semantic_search.py` and its composition over W5D3's `ChromaVectorStoreManager`:
> 1. Does extending W5D3 via `SemanticSearchService` avoid recreating vector infrastructure while adding clean similarity thresholding (`min_similarity`) and `where` filtering?
> 2. Are exact cosine similarity transforms (`1.0 - cosine_distance`) valid given `hnsw:space='cosine'`?

## Interaction 2 - Retrieval Evaluation Dataset, Metrics & Failure Modes
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `W5D4/data/raw/retrieval_eval_dataset.json`, `W5D4/tests/test_w5d4.py`, and `reports/retrieval_evaluation_report.md`:
> 1. Do my Precision@3, Recall@3, and MRR comparisons between unfiltered and category-filtered retrieval, including paraphrased non-keyword queries and out-of-domain threshold filtering, cover the right evaluation dimensions?
> 2. Are bi-encoder dense embedding limitations (numeric sensitivity, similarity floor tuning) accurately explained?
