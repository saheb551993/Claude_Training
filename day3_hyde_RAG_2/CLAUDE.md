# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
pip install -r requirements.txt
python3 -m uvicorn app:app --host 127.0.0.1 --port 8000   # run from repo root (static/ and .env paths are relative)
```

There is no test suite, linter, or build step. Verify by hand: `curl -F files=@some.txt localhost:8000/upload`, then `POST /query` with `{"query": "..."}`.

Config lives in `.env` (`OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, default `anthropic/claude-sonnet-5.5`). `hyde.py` reads the key at import time and fails to start without it.

## Architecture

FastAPI app serving a single-page UI (`static/index.html`, vanilla JS, no build). Three modules:

- `app.py` – routes only: `/upload`, `/docs-list`, `/query`, `/reset`, `/`.
- `rag.py` – module-level global state: `chunks` list and `_matrix` of embeddings, rebuilt in full on every upload (`_rebuild`). Uses `sentence-transformers` (all-MiniLM-L6-v2); if that fails to load (e.g. offline) it silently falls back to TF-IDF. The TF-IDF vectorizer is refit on every upload, so `embed()` only works after at least one document is added. Storage is in-memory only, so data is lost on restart and the app is single-user.
- `hyde.py` – the HyDE pipeline in `run()`: (1) Sonnet via OpenRouter writes 5 hypothetical passages as JSON, each with a self-rated confidence; (2) each is embedded and used to retrieve the top 3 chunks; (3) the displayed confidence = 0.6 × retrieval similarity + 0.4 × model self-rating, and the top 3 hypotheses are returned; (4) the final answer is generated from chunks retrieved with the *mean* of all hypothesis embeddings. The final answer, not the hypotheses, is the grounded output.

The frontend consumes the `/query` response shape (`answer`, `sources`, `hypotheses[].{text,confidence,grounding,model_confidence,evidence}`). Changing it requires editing both `hyde.py` and the render code in `index.html`.

`hyde.hypotheses()` parses the LLM reply with a regex for a JSON array and has no retry, so malformed output surfaces as a 502 from `/query`.
