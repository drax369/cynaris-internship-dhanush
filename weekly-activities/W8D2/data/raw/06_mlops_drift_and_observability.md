# MLOps Drift Detection and Experimental Hygiene

## 1. Disjoint Validation vs Held-Out Evaluation Splits
Tuning retrieval parameters directly against the final evaluation set causes subtle hyperparameter overfitting and invalidated benchmark claims. Sound experimental discipline freezes an immutable baseline run first, sweeps candidate chunk_size and top_k values strictly on a separate development calibration set, locks the chosen configuration, and evaluates once on the untouched held-out set.

## 2. Re-Indexing Triggers and Telemetry Lineage
Persistent MLOps tracking logs parameters, metric scores, and latencies into a local SQLite MLflow backend (`sqlite:///mlflow.db`). Retraining or re-indexing triggers fire automatically whenever sustained low similarity signals vocabulary shift across incoming queries or when source manual revisions alter more than 20 percent of indexed SHA-256 chunk hashes.

## 3. Runtime Store Exclusion Rules
Generated runtime databases such as Chroma SQLite files and MLflow tracking stores must remain excluded from Git commits because they contain binary HNSW segments and can be deterministically reconstructed from raw markdown sources.
