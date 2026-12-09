# CLAD Data Directory

- `raw/`: Reserved for external/raw ingestion (empty in synthetic-only distribution).
- `synthetic/`: Stores generated `clad_synthetic_transactions.csv` produced by `python -m src.data.generator`.
- `processed/`: Stores SQLite (`clad_audit.db`) and JSONL (`clad_audit.jsonl`) audit logs.
