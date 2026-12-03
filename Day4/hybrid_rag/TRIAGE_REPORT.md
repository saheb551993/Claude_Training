# Code Review Triage Report: hybrid_rag

Method: read-only review of all files, following `.claude/agents/code-review-triage.md`. Nothing was executed (no pytest, server, evals or regex runs), so regex and model behaviour below is from reading code only.

**Verdict: BLOCK.** No secrets are committed and the server binds to loopback by default (server.py:136). But the safety guardrails can be bypassed or weakened, and the config and admin endpoints have no auth.

| Tier | File:line | Issue | Route |
|---|---|---|---|
| P0 | src/ingest.py:6-12, guardrails.py:8, agent.py:22,39-43 | PHI scrub covers only SSN (dashes), MRN, email and dashed phones. Names, DOB, addresses, member IDs, undashed SSNs and "(555) 123-4567" pass through to OpenRouter. | security-review, human owner |
| P0 | src/ingest.py:9 | Email allowlist `@(?!examplehealth\.org)` is a prefix check, so `x@examplehealth.org.evil.com` is not redacted. | security-review |
| P0 | src/guardrails.py:4 | Emergency regex misses "shortness of breath", "chest tightness", "kill myself", "want to die", seizure, anaphylaxis, and the curly apostrophe in "can’t". No 988 pointer for suicide. | security-review + test |
| P0/P1 | src/agent.py:28, server.py:25-27, retrieval.py:78 | Abstention only fires when a rerank score exists. Modes dense, bm25, hybrid (offered in the UI) or `rerank.enabled=false` skip it, so the LLM answers from irrelevant context. `mode` is unvalidated. | code-review (high) + test |
| P1 | src/retrieval.py:96 | Reranker scores in [0,1] are kept raw and others are sigmoided, so ordering and the 0.3 threshold are inconsistent. | code-review + test |
| P1 | server.py:68-71, config.py:19-24 | `PUT /api/config` has no auth or validation. `min_rerank_score` can be zeroed, the model swapped, bad types give 500, and `bool("false")` is True. | code-review + validation test |
| P1 | server.py:73-76,102-120 | `/api/ingest`, `/api/eval`, `/api/loadtest` unauthenticated and expensive. `users` unbounded, rebuild races with queries, lazy agent init races, live request list grows without bound, CSRF/DNS rebinding plausible (unverified). | code-review + Origin/token check |
| P1 | indexing.py:41, pipeline.py:23 | `pickle.load` of the store files. Low risk while store/ stays local. | security-review |
| P1 | embedding.py:23-25, pipeline.py:24 | Silent fallback to a 256-dim hash embedder. An index built with 768-dim bge and loaded with the fallback breaks. | code-review + test |
| P1 | agent.py:9-11,44-46,57 | No-diagnosis and no-dosing rules rely on the prompt only. The LLM output is unchecked and the disclaimer is only enforced in the no-key path. | code-review |
| P2 | server.py:55 | Raw upstream exception text is streamed to the browser. | code-review |
| P2 | results.json (wer), agent.py:54-57, run_eval.py:31 | WER mean 7.28 is meaningless: answers are far longer than the short references. | code-review |
| P2 | metrics.py:44,51; server.py:17,51-52 | `except Exception: pass` hides LLM failures. Tokens/sec uses inconsistent definitions. TTFT is measured from retrieval start. | code-review |
| P2 | eval/run_eval.py, qa_set.jsonl | 14 questions, recall saturated at 1.0, substring matching is weak, emergency recall tested on one query, `thr` unused. | simplify + expand set |
| P2 | src/retrieval.py:74 | `graph_boost` 0.02 exceeds the max single-list RRF term (1/61), so it may bury lexical matches (unverified). | code-review |
| P2 | src/ingest.py:37 | `"policy" in str(p)` tests the full path. | simplify |
| P3 | ui/app.js:1,13,17 | No XSS found (attributes double-quoted, tokens via textContent). | none |
| P3 | ui/app.js:27,38,49 | Banner says "escalating to staff" but no handoff exists. No fetch error handling. | none |
| P3 | .gitignore | Missing `.env.*`, `.venv/`, `.pytest_cache/`. | none |

## Missing tests (tests/test_pipeline.py)
1. Abstains in dense, bm25 and hybrid modes, with an invalid mode and with `rerank.enabled=False`.
2. Emergency variants: shortness of breath, kill myself, curly-apostrophe "can’t breathe", chest tightness.
3. Redaction edge cases: undashed SSN, "(555) 123-4567", `x@examplehealth.org.evil.com`, DOB.
4. Rerank score monotonicity with mixed logits.
5. Config update validation: bad types, negative top_k, score bounds.
6. Embedder dimension mismatch is rejected on load.
7. Server tests with TestClient: invalid mode returns 422, loadtest bounds, auth/Origin on mutating endpoints, no raw exception text in SSE.
8. WER sanity and load_test error counting.

## Suggested order
1. Abstention bypass: validate `mode`, make abstention independent of rerank mode.
2. PHI scrub and email regex, then security-review and a human owner.
3. Emergency regex coverage plus 988.
4. Rerank score normalisation.
5. Config/admin endpoint auth, validation, CSRF, rebuild locking.
6. Embedder fallback mismatch.
7. Metric definitions and eval set.

## Not checked
pytest, the server, evals, regex execution, embedding and reranker models, binary store/ files, ui/app.css, FastAPI content-type behaviour for CSRF, OpenRouter error contents, pinned dependency versions.

## Second run (`code-review-triage` agent): confirmations and additions
Verdict also BLOCK. Static read only, no tests or server run. It confirms the abstention bypass, emergency regex gaps, unauthenticated admin endpoints, mixed-scale rerank scores, embedder fallback, pickle trust and the WER problem. New or sharper items:

| Tier | File:line | Issue | Route |
|---|---|---|---|
| P0 candidate | agent.py:9-11,40-43; ingest.py:57 | Diagnosis/dosing safety is prompt-only, with no output check. Retrieved text goes into the prompt unsanitised, and `load_html` leaves script/style text in (prompt-injection surface). Exploitability untested. | code-review (high), human owner |
| P1 | ingest.py:11-12,23-28 | A comment says phones are redacted in patient-record docs, but `_doc` never passes `strip_phone`, so phone numbers in documents are never redacted. | security-review |
| P1 | agent.py:40,53-56; server.py:55 | OpenAI client has no timeout, SDK retries apply, and `answer()` catches only `RuntimeError`, so API errors crash `run_demo` and the eval. | code-review + test |
| P1 | server.py:20-23,75; indexing.py:22-25 | Rebuild is non-atomic: `bm25.pkl` and Chroma can diverge and ids misalign. `rerank` model init is also unlocked. | code-review + test |
| P2 | tokenization.py:27-32 | `keep_negations: false` is a no-op, and "can’t"/"don’t" are not treated as negations. | simplify + test |
| P2 | metrics.py:51-57; server.py:17,97 | "tokens" are SSE chunks. Load-test `gen_time` subtracts evidence time, not TTFT. Latency p50 includes instant abstain/escalation replies. | code-review |
| P2 | run_eval.py:25-31 | With no API key, WER compares the reference to concatenated chunks, not a generated answer. `prepare` runs twice per question. | code-review |
| P2 | retrieval.py:72; ingest.py:42-44 | Possible case mismatch between lowercase entity names and raw drug names in the graph (unverified). | code-review + test |
| P2 | app.js:68,72-73 | `results.json` values go into `innerHTML` without `esc()`. Server-written numerics, so low risk. | simplify |
| P2 | pipeline.py:12 | A new `Embedder` is loaded on every `/api/ingest`. | simplify |

Extra missing tests: `stroke of luck` false-positive pinning, non-dict config body returns 4xx, phone redaction in docs, Chroma/BM25 id alignment after rebuild, `answer()` timeout handling, `wer`/`load_test` unit tests.

Reviewer disagreement: the first run rated the `PUT /api/config` and admin endpoints P1 and the HOST override as not P0. Both runs agree the default bind is 127.0.0.1.
