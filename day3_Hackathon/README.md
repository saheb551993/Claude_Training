# PwC India Multi-RAG Benchmark

Comparative benchmark of Standard RAG, HyDE RAG and Graph RAG (LangChain + LangGraph) for domain-grounded QA across Tax, Risk Advisory (GRC) and Deal Advisory. All sample data is synthetic.

## Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
cp .env.example .env        # then set OPENROUTER_API_KEY
```

## Sample corpus and ingestion
```bash
.venv/bin/python backend/scripts/generate_corpus.py        # (re)generate data/corpus (synthetic, 13 documents)
cd backend && ../.venv/bin/python -m app.ingest            # ingestion summary + provenance validation
```
Install CPU-only torch before the other requirements: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Build the index and run the app
```bash
cd backend && ../.venv/bin/python -m app.indexer                      # chunk, embed (bge-m3), extract graph (LLM calls)
../.venv/bin/uvicorn app.main:app --port 8000                          # then open http://localhost:8000
```
Known deviations: numpy vector search instead of Chroma/HNSW; lightweight rerank instead of a cross-encoder;
Node2Vec-style embeddings via SVD (gensim unavailable on Python 3.14); uploads are ingested but need an indexer re-run.

## Checks
```bash
cd backend && ../.venv/bin/python -m pytest -q     # unit tests
cd .. && .venv/bin/python backend/scripts/check_llm.py   # LLM connectivity
```

## Layout
- `backend/app/` — FastAPI app, pipelines, config (`config.py` holds the 4 hyperparameters)
- `frontend/` — React UI (5 tabs)
- `data/corpus/` — synthetic sample documents; `data/index/` — generated indexes (git-ignored)
- `eval/` — ground-truth questions and KPI harness
- `docs/TRACEABILITY.md` — spec requirement → implementation map

Secrets live only in `.env` (git-ignored).
