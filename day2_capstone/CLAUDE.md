# Healthcare RAG Capstone

Deterministic 6-stage Healthcare RAG + multi-agent Streamlit app. Strictly INFORMATIONAL synthesis of
SOPs/protocols. NEVER diagnosis, treatment recommendation, causality judgment, or autonomous regulatory determination.
All corpus content is SYNTHETIC/fictional.

## Hard rules (enforced by hooks + validators; details in .claude/skills/)
1. OpenRouter key only from the sidebar -> st.session_state (type='password'). Never hardcode, log, persist, commit, or put in traces.
2. Redact PHI/PII locally BEFORE any external LLM call. Log hashes + entity counts, never raw PHI.
3. Triage routes: DIRECT_GREETING | RAG_PROTOCOL_LOOKUP | CLARIFICATION_NEEDED | CLINICAL_BOUNDARY_BLOCK.
   Block/greeting/clarification never reach retrieval or generation. Triage failure never defaults to RAG.
4. Answers cite retrieved chunks (per section). Top dense cosine similarity < 0.40 => abstain, no generation.
5. Disclaimer is appended by code, never by the model. Numbers/doses must appear verbatim in cited sources.
6. Deterministic: temperature 0 where supported, rule-first routing, stable tie-breaks, Pydantic v2 for all agent/LLM I/O.
   Model policy: ONLY anthropic/claude-sonnet-5.5 may be called (triage, generation, judge); it ignores temperature/seed on OpenRouter.
7. ReAct (multi-intent triage only): max_iterations = 5; circuit breaker after 2 duplicate tool failures.
8. Fallbacks degrade gracefully but never skip redaction, boundary block or citation validation.
   Audit write failure => no answer. No silent model swaps.
9. Version everything that shapes an answer (prompts, corpus manifest, embedder, config, rules); record hashes.

## Architecture (see docs/ARCHITECTURE.md)
Front door: safety/redactor.py -> triage/router.py. Stages (src/healthrag/stages/):
normalize -> chunk (overlap 10-15%, tables atomic) -> embed (L2-normalized) -> index -> retrieve+rerank -> generate+validate.
Every step returns a StageTrace (trace.py); the Streamlit UI is a thin view over PipelineTrace.

## Layout
app.py | src/healthrag/ | review/ (rules engine, code-review agent, diagnostics) | data/ (corpus, synonyms)
tests/ | logs/ | docs/ | .claude/{skills,agents,hooks,settings.json}

## Conventions
- Python 3.14 (the only version tested; 3.11-3.13 are unverified), type hints. No Streamlit imports inside src/healthrag/. Stages read config dataclasses, never widgets.
- Dev audit: hooks append hash-chained entries to logs/claude_dev_audit.jsonl. Runtime audit: logs/runtime_audit.jsonl.
- Verify OpenRouter endpoints/fields (key info, models, usage/cost) against docs before coding to them.
- Never edit logs/ or hook scripts to bypass a block; fix the cause.

## Commands
- Run: streamlit run app.py
- Test: python -m pytest tests -q
- Code-review audit: python -m review.run_audit

## Governance
Skills (.claude/skills/): healthcare-rag-architect, openrouter-phi-security, clinical-harness-auditor.
Agent: .claude/agents/code-review-agent.md (read-only). Hooks: .claude/hooks/pre_tool_guard.py, post_tool_audit.py.
Update this file when architecture, commands or rules change.
