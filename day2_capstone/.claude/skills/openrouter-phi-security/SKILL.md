---
name: openrouter-phi-security
description: Use when building or reviewing Streamlit UI components, the OpenRouter client wrapper, logging, audit writers or anything touching the API key or PHI. Verifies st.session_state isolation of the key (type='password'), zero secrets/PHI in disk/logs/git, PHI redaction before any external call, and exponential backoff on HTTP 429.
---

# openrouter-phi-security

Machine-readable rules live in `rules/*.yaml` and are enforced by `review/rules_engine.py`
(PreToolUse hook, pre-commit hook, Code-Review Agent, Tab 3). This file explains the intent.

## Rules (see rules/security.yaml, rules/phi.yaml)
- **Key handling (SEC-001/002/006):** the OpenRouter key exists only in `st.session_state`, entered via
  `st.text_input(type="password")`. Never hardcode it, write it to disk, log it, put it in a trace,
  config snapshot, audit record, test fixture or commit.
- **Logging (SEC-003):** print/logging may receive hashes, counts and IDs only. Never the key, raw query or PHI.
- **Network (SEC-004/005):** every HTTP call has an explicit timeout. HTTP 429 uses bounded exponential
  backoff with jitter (base 1s, x2, cap 16s, max 4 retries); 401, timeouts and malformed JSON degrade to a
  clear user-facing error, never a crash and never a silent model swap.
- **PHI (PHI-001..005):** redact locally (src/healthrag/safety/redactor.py) BEFORE any external LLM call.
  Replace identifiers with typed placeholders. Fake PHI is allowed only in files that carry the
  `SYNTHETIC` marker under `data/corpus/synthetic/` or `tests/fixtures/`.
- **Audit:** log query hash, entity counts per type, route, chunk IDs, config snapshot, model, token/cost.
  Audit write failure means no answer is shown.
- **Code hygiene (SEC-007/008):** no swallowed exceptions; close resources.

## When invoked
Before writing or editing UI/client/audit code, re-read these rules; after, run
`python -m review.run_audit` and fix every critical/high finding.
