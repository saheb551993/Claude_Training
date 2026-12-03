# Healthcare RAG Assistant (Streamlit)

Upload PDF / Word files, paste an OpenRouter key, chat with **Claude Sonnet 5.5**
(`anthropic/claude-sonnet-5.5`) over your documents, with `[S#]` citations. The UI also shows the
architecture recommendations, the hyper-parameters in effect, and measured KPIs.

## Run locally
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
First launch downloads the embedding (~210 MB) and reranker (~80 MB) ONNX models.

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo (`app.py`, `rag/`, `requirements.txt`, `.streamlit/`).
2. share.streamlit.io -> New app -> pick repo, branch, `app.py`.
3. No secrets needed: each user pastes their own OpenRouter key in the sidebar.
Memory: the default stack fits in ~1 GB; for tighter limits pick `bge-small-en-v1.5` in the sidebar.
For PHI, deploy inside your own VPC (Docker / Streamlit in Snowflake / internal host) instead.

## Layout
| File | Role |
|---|---|
| `app.py` | UI: key, upload, hyper-parameters, chat, architecture + KPI tabs |
| `rag/loaders.py` | PDF/DOCX parsing, header/footer stripping, heading + table detection |
| `rag/chunking.py` | Structure-aware parent/child chunking, exact embedder-token counts |
| `rag/index.py` | FAISS HNSW + BM25 -> RRF -> cross-encoder rerank -> parent expansion |
| `rag/llm.py` | Anthropic SDK pointed at OpenRouter's `/api/v1/messages`, streaming |
| `rag/evaluate.py` | Offline retrieval ablation (dense / BM25 / hybrid / +rerank) |
| `rag/config.py` | Defaults, the three scored recommendations, KPI targets |

## Known limits
- Scanned PDFs need OCR first (the app warns when a PDF has almost no text). Legacy `.doc` is unsupported.
- Heading detection for PDFs is heuristic; DOCX uses real heading styles.
- Index lives in session memory; it is rebuilt per browser session (embeddings are cached per file).
- The ablation KPI uses synthetic queries from your own text (optimistic). Validate with a clinician-reviewed question set against the target KPIs.
- Not a medical device; outputs need clinical review.
