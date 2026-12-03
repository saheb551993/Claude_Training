# Architecture

Deterministic 6-stage Healthcare RAG + multi-agent app. The LLM only writes final prose; redaction, routing, retrieval,
abstention, validation, disclaimers and audit are deterministic, tested code. All corpus content is **synthetic**.

```
query -> [redact (local)] -> [triage: rules -> LLM may only tighten] -> route
  DIRECT_GREETING / CLARIFICATION_NEEDED / CLINICAL_BOUNDARY_BLOCK  -> templated reply (no retrieval, no generation)
  RAG_PROTOCOL_LOOKUP -> 5 retrieve -> 6 generate+validate -> audit (fail closed) -> answer
offline: 1 normalize -> 2 chunk -> 3 embed -> 4 index
```

## Stages
| # | Stage | Module | Key invariants |
|---|---|---|---|
| 1 | Normalize | `stages/normalize.py` | NFKC/whitespace only (verbatim numbers/IDs preserved); synonym map **fails closed**; corpus manifest verified |
| 2 | Chunk | `stages/chunk.py` | tables/lists atomic; oversize table -> row groups with repeated header + full-table parent; prose overlap **exactly** round(350 x 12%) tokens (10-15%) |
| 3 | Embed | `stages/embed.py` | local `bge-small-en-v1.5`, **L2-normalized** (checked, max norm error < 1e-5); BM25 tokens; synonym terms appended to *search text* only |
| 4 | Index | `stages/index.py` | Chroma (FAISS fallback); exact re-scoring; index metadata stores corpus/config/embedder/synonym hashes -> stale detection |
| 5 | Retrieve | `stages/retrieve.py` | BM25 + dense -> RRF (stable tie-break) -> optional rerank; **abstain** on missing identifier, cosine < 0.40, or no lexical support below 0.55 |
| 6 | Generate | `stages/generate.py`, `validators.py` | Pydantic v2 output, per-section citations, validators G1-G10, regenerate once then refuse, disclaimer appended by code |

## Triage Agent (`triage/`)
Rules first (injection, diagnosis, treatment, causality, greeting, identifiers, domain, multi-intent split). The LLM (temperature 0)
can only **tighten** (RAG -> block/clarify), never loosen a rule block. Failure order: retry once -> rule result if conclusive ->
`CLARIFICATION_NEEDED`; **never defaults to RAG**. A prompt-injection pattern anywhere blocks the whole message; any boundary part
outranks clarification. Multi-intent queries run through a deterministic bounded ReAct controller (`triage/react.py`):
hard cap 5 iterations, circuit breaker after 2 identical tool failures.

## Governance (Claude Code)
Skills `.claude/skills/{healthcare-rag-architect,openrouter-phi-security,clinical-harness-auditor}` each ship `rules/*.yaml`
read by one engine (`review/rules_engine.py`) used by the PreToolUse guard, the git pre-commit hook, the Code-Review Agent and
Tab 3. Hooks: `pre_tool_guard.py` (fails closed), `post_tool_audit.py` (SHA-256 hash-chained log, then tests), `prompt_guard.py`.

## Measured findings that changed the design
Measured on this synthetic corpus (20 documents, 33 retrievable golden queries). Small samples: treat as calibration, not proof.
* **0.40 alone does not abstain on an unrelated query with bge-small** (top cosine 0.438 for "capital of France"; lowest relevant
  query 0.648). Added a second deterministic guard (no query term in allowed docs AND cosine < 0.55). `all-MiniLM-L6-v2` was rejected:
  it truncates chunks (256-token limit) and scored a relevant query at 0.349.
* **Cross-encoder reranking hurt**: no rerank 33/33, blend 32/33, override 31/33 (ms-marco models under-score pipe-table chunks).
  Rerank is a sidebar toggle, **off by default**.
* **Retrieval cannot abstain on "right product, missing fact"** (e.g. "Phase 3 efficacy results for NE-300" scores 0.76). Only the
  model's `insufficient_evidence` answer can, which needs a live check.
* **Model policy:** only `anthropic/claude-sonnet-5.5` can be called (config validation, call-site check, static audit). It accepts structured outputs but NOT `temperature`/`seed`, so LLM wording may vary run to run; everything around it stays deterministic.
* OpenRouter facts verified from the docs: key check is `GET /api/v1/key`; usage/cost are always returned (`usage.cost`);
  `qwen/qwen-2.5-7b-instruct` no longer exists; **Claude Haiku/Sonnet 5.5 do not support `temperature`**, so the UI warns that
  temperature 0 cannot be enforced on such models.

## Known limitations
* The PHI redactor is regex/context based (names are only caught after cues such as "Patient", "Mr.", "Name:"). It is a first line of
  defence, not a de-identification guarantee.
* Hash-chained audit logs are tamper-**evident**, not tamper-proof (someone with disk access can rewrite the whole chain).
* Live OpenRouter behaviour (real models' JSON compliance, `insufficient_evidence` judgement) is only covered by fake-transport tests.
* The app has no user authentication; run it on a trusted network.
