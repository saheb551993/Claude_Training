# Document Chatbot (RAG) – Streamlit + OpenRouter + Claude Sonnet 5.5

Upload PDF / Word (.docx) files, paste your OpenRouter key in the sidebar, and chat. Answers cite file and page/section.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder (`app.py`, `rag.py`, `requirements.txt`) to a GitHub repo.
2. Go to https://share.streamlit.io → **Create app** → pick the repo, branch, and `app.py` as the main file.
3. Deploy. No secrets are needed: each user enters their own OpenRouter key in the UI (held only in session memory).

## How it works
- `rag.py`: extracts text (pypdf / python-docx), splits into overlapping ~220-word chunks, builds a TF-IDF index (local, no embedding API).
- `app.py`: retrieves the top 5 chunks per question and sends them with recent chat history to `anthropic/claude-sonnet-5.5` via OpenRouter, streaming the reply.

## Limits
- Scanned/image-only PDFs have no extractable text (no OCR). Legacy `.doc` is not supported.
- Retrieval is keyword-based (TF-IDF), so it matches wording rather than meaning. Swap `Index` in `rag.py` for an embedding-based one if needed.
