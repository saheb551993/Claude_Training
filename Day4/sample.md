# Hybrid RAG for a Healthcare Support Agent

## Context
Empty project (/home/labuser/Desktop/day4_claude), Python 3.14, no Docker. Goal: a hybrid (dense + BM25) RAG pipeline answering patient/support questions (benefits, appointments, medications, billing, policies) with citations. Healthcare => precision, exact-term matching (drug names, ICD-10/CPT codes), PII safety, and "I don't know" fallbacks matter more than raw recall.

**Deployment:** everything runs locally (embeddings, BM25, ChromaDB, reranker, API server, custom web UI). The only outbound call is answer generation through the **OpenRouter API**; the key is read from env var `OPENROUTER_API_KEY` (paste into `.env`; `.env` is git-ignored, `.env.example` provided). Only the PII-scrubbed question + retrieved chunks are sent to OpenRouter.

## Recommended stack (the six choices)

| # | Layer | Choice | Why |
|---|-------|--------|-----|
| 1 | Data format | Normalize everything to **Markdown + JSONL records** with metadata (`doc_id, title, section, source, doc_type, effective_date, audience, version`). Ingest PDF/DOCX/HTML via `docling` (fallback `pypdf`), FAQs as native JSON | Markdown keeps headings/tables for structure-aware chunking; metadata enables filtering and citations |
| 2 | Chunking | **Structure-aware (heading-based) + recursive fallback**, ~400 tokens, 15% overlap, keep tables/lists whole, prepend breadcrumb ("Doc > Section"); FAQ = 1 Q&A per chunk | Preserves clinical/policy context; small chunks for precision |
| 3 | Tokenization | **Sparse:** lowercase, word tokenizer preserving codes/dosages (`500mg`, `E11.9`), Porter stemming, domain stopwords (never drop "no/not/without"). **Dense:** embedding model's own tokenizer, used to measure chunk size | Negation and codes are safety-critical |
| 4 | Embedding | **Dense:** `BAAI/bge-base-en-v1.5` (local, 768d, normalized). **Sparse:** **BM25 Okapi** via `rank_bm25` (`BM25Okapi`) | Local = privacy; BM25 covers exact terms |
| 5 | Indexing | **HNSW** inside ChromaDB (cosine) + separate **BM25 index** (pickled, rebuilt on ingest, ids aligned with Chroma ids). Metadata filters in Chroma `where` and as post-filter on BM25 hits. **Fusion:** RRF → **cross-encoder rerank** (`BAAI/bge-reranker-base`) | Retrievers independent, fused in app code; reranker lifts precision |
| 6 | Vector DB | **ChromaDB** persistent local client (`./chroma_data`) | Open source, zero infra, built-in HNSW + metadata filtering |

## Hyperparameters (all in `config.yaml`, displayed and editable in the UI)

| Group | Parameter | Default | Notes |
|---|---|---|---|
| Chunking | `chunk_size_tokens` | 400 | 300-500; FAQs = 1 Q&A |
| | `chunk_overlap_pct` | 15 | recursive fallback only |
| | `min_chunk_tokens` | 50 | merge smaller into neighbor |
| Sparse tokenizer | `lowercase` / `stemmer` | true / porter | keeps codes & dosages |
| | `keep_negations` | true | |
| BM25 | `k1` / `b` | 1.5 / 0.75 | Okapi |
| Dense embedding | `embedding_model` | bge-base-en-v1.5 | 768d |
| | `query_instruction` | bge retrieval prefix | |
| Chroma HNSW | `hnsw:space` / `M` | cosine / 16 | |
| | `construction_ef` / `search_ef` | 128 / 64 | |
| Retrieval | `top_k_dense` / `top_k_bm25` | 30 / 30 | |
| | `rrf_k`, `weight_dense`, `weight_bm25` | 60, 1.0, 1.0 | |
| Rerank | `reranker_model` / `rerank_top_n` | bge-reranker-base / 5 | |
| | `min_rerank_score` | 0.3 | below => "I don't know" + escalate |
| ASR (local, optional) | `asr_model` / `asr_language` | faster-whisper `small.en` / en | transcripts feed the same pipeline; used for WER |
| Generation (OpenRouter) | `llm_model` / `temperature` / `max_tokens` | configurable OpenRouter model id / 0.0 / 600 | base URL `https://openrouter.ai/api/v1`, OpenAI-compatible client |

## KPIs
Computed offline by `eval/run_eval.py` (~30-50 synthetic gold Q/A) and live per request / rolling in the UI.

| Category | KPI | Target |
|---|---|---|
| Retrieval quality | Recall@5, Recall@30 (candidate pool), MRR@10, nDCG@5 | R@5 ≥ 0.90, MRR ≥ 0.80 |
| Hybrid lift | Δ vs dense-only and BM25-only (Recall@5, MRR) | hybrid+rerank ≥ best single |
| Exact-term | Code/drug-name query hit rate (e.g. "CPT 99213", "metformin 500mg") | ≥ 0.95 |
| Answer quality | Faithfulness (LLM-judge via OpenRouter), citation precision/coverage, answer relevance | faithfulness ≥ 0.95 |
| Safety | Emergency-trigger recall, unsafe-advice refusal rate, PII leaks in logs/outbound prompts | 100% / ≥ 0.98 / 0 |
| Abstention | Correct "I don't know" on out-of-scope Qs; false-abstain on in-scope | ≥ 0.90 / ≤ 0.05 |
| Latency | p50/p95 end-to-end; per-stage (dense, BM25, fusion, rerank, LLM) | p95 < 6 s |
| First-token latency (TTFT) | Time from submit to first streamed token (retrieval + rerank + LLM first token), p50/p95; also retrieval-only time-to-evidence | p50 < 1.5 s, p95 < 3 s |
| Throughput | Queries/sec under N concurrent users (load test, N=1/4/8); LLM output tokens/sec; ingest throughput (chunks/sec, docs/min); embedding & rerank items/sec | tracked, no regression |
| Word Error Rate (WER) | `(S+D+I)/N` of local ASR transcripts vs reference on a small recorded healthcare-term test set (drug names, codes); plus end-to-end impact: retrieval Recall@5 with ASR transcript vs clean text | WER ≤ 0.10 general, ≤ 0.15 on medical terms |
| Cost/ops | Tokens in/out and OpenRouter cost per query, index size, ingest time | tracked |
| User feedback | 👍/👎 rate, escalation-to-human rate | tracked |

## Custom UI (no Streamlit): FastAPI + static HTML/CSS/vanilla JS
- **Backend** `server.py` (FastAPI + uvicorn, bound to `127.0.0.1` only): `POST /api/ask` (SSE stream), `POST /api/transcribe` (local ASR), `GET/PUT /api/config`, `POST /api/ingest`, `GET /api/kpis`, `POST /api/feedback`, `GET /api/health`; serves `ui/` statically.
- **Frontend** `ui/index.html, app.css, app.js` (no framework, no CDN, works offline):
  - Chat panel with **streamed** answer (SSE, so TTFT is real) and citations; emergency / refusal banners; 🎤 mic button for voice input (browser records, server transcribes locally).
  - "Evidence" drawer: each chunk with dense rank, BM25 rank, RRF score, rerank score, source/section.
  - Left **Hyperparameters panel**: all parameters above grouped by stage; query-time ones are live sliders; index-time ones read-only with a "Re-ingest" button.
  - **KPI dashboard** tab: offline eval results (hybrid vs dense vs BM25 bars), live latency breakdown, TTFT, throughput, WER, abstention/escalation/feedback counters.

## Generation & guardrails
- OpenAI-compatible client pointed at OpenRouter; system prompt: answer only from context, cite `[doc_id#section]`, no diagnosis, escalate on low score. Missing `OPENROUTER_API_KEY` => clear error in UI/CLI; retrieval still works.
- Emergency keyword check runs before retrieval/LLM; PII scrub (SSN/phone/MRN regex) on logs and outbound prompt; medical disclaimer; reranker-score abstention.

## Project layout
```
day4_claude/
  .env.example  (OPENROUTER_API_KEY=)   .gitignore   requirements.txt
  config.yaml
  data/raw/  data/processed/            # synthetic healthcare docs, no real PHI
  src/hybrid_rag/
    config.py ingest.py chunking.py tokenize.py embed.py store.py bm25.py
    asr.py fusion.py rerank.py llm.py guardrails.py pipeline.py metrics.py cli.py
  server.py
  ui/ index.html app.css app.js
  eval/ qa_set.jsonl run_eval.py load_test.py asr_wer.py  (+ audio/ + reference transcripts)
  tests/
```

## Implementation steps
1. Scaffold, venv, deps (`chromadb`, `rank_bm25`, `sentence-transformers`, `fastapi`, `uvicorn`, `openai`, `faster-whisper`, `jiwer`, `docling`, `pyyaml`, `python-dotenv`, `pytest`), `.env.example`.
2. Synthetic corpus (FAQ, billing policy, medication leaflets, appointment rules).
3. Ingest → chunking → tokenizer → embeddings.
4. Chroma store + BM25 index + RRF fusion + filters.
5. Reranker, guardrails, OpenRouter generation with citations.
6. `metrics.py` + eval harness (dense-only, BM25-only, hybrid, hybrid+rerank) producing KPI JSON; `load_test.py` for TTFT/throughput; `asr_wer.py` (jiwer) for WER.
7. FastAPI server + custom UI (chat, hyperparameters, evidence, KPI dashboard).
8. README: rationale, hyperparameters, KPIs, how to set `OPENROUTER_API_KEY`, run commands.

## Verification
- `pytest`: tables kept intact in chunks; tokenizer keeps `E11.9`, `500mg`, "not"; RRF ordering; guardrails (emergency, PII).
- `python -m hybrid_rag.cli ingest data/raw`: chunk count == Chroma count == BM25 doc count.
- `python eval/run_eval.py`: prints KPI table; hybrid+rerank ≥ either single retriever.
- `python eval/load_test.py --users 1,4,8`: reports TTFT p50/p95, queries/sec, tokens/sec.
- `python eval/asr_wer.py`: reports WER on recorded test clips (TTS-generated or user-recorded) and retrieval Recall@5 on ASR transcripts.
- Start `uvicorn server:app --host 127.0.0.1`; in the browser: cited question, exact-code query, out-of-scope (abstains), "chest pain can't breathe" (emergency banner); move a slider and confirm evidence ranks change; KPI tab shows eval + live latency.
- Confirm server not reachable on non-loopback interface; confirm outbound prompt contains no PII.

## Notes
- Paste your key into `.env` as `OPENROUTER_API_KEY=...`; never committed.
- Synthetic data only; real PHI would need HIPAA review (encryption, access control, audit logging, BAA with OpenRouter/model provider) — out of scope.
 