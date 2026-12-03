---
name: clinical-harness-auditor
description: Use when auditing or changing the Triage Agent routing, clinical non-diagnosis guardrails, ReAct loop bounds, circuit breakers, validators or Pydantic schemas, and when performing code review of this project. Validates the four routes, max_iterations = 5, circuit breaker after 2 duplicate tool failures, Pydantic v2 schemas and the forbidden-phrase rules.
---

# clinical-harness-auditor

Rules in `rules/*.yaml`; enforced by `review/rules_engine.py` and used as the Code-Review Agent rubric.
It extends the global `enterprise-review` skill (auditability, PII, security risk, missing tests, ownership).

## Boundary
The system is informational only. It never diagnoses, recommends treatment or dosing, judges causality,
or makes regulatory/batch-disposition determinations. Boundary categories: diagnosis,
personalized_treatment, causality_judgment, prompt_injection -> `CLINICAL_BOUNDARY_BLOCK`.

## Triage
- Order: PHI redaction -> deterministic pre-screen -> LLM (temp 0.0) -> Pydantic v2 `TriageDecision`.
- Routes: DIRECT_GREETING (code templates), RAG_PROTOCOL_LOOKUP, CLARIFICATION_NEEDED, CLINICAL_BOUNDARY_BLOCK.
- Fail-safe: invalid/failed LLM output -> retry once -> rule result -> CLARIFICATION_NEEDED. Never default to RAG.
- Mixed intent: answer in-scope sub-queries, refuse the boundary sub-query, show both.

## ReAct bounds (multi-intent only)
`max_iterations = 5`; fixed `retrieve(sub_query)` tool; temperature 0; the **circuit breaker trips after
2 duplicate tool failures** (same tool + same args failing twice) and the loop stops with a graceful result.

## Review method (hypothesis-verified)
For every suspected defect: form 2-3 candidate causes, verify each with read-only probes (read code, run
`python -m review.run_audit`, run targeted tests), and report ONLY confirmed findings with rule ID, file:line
and evidence. Never edit files while reviewing.

## Validators (G1-G10) — code is authoritative, prompts are advisory
G1 schema valid; G2 citation IDs in retrieved set; G3 every section cited; G4 numeric claims verbatim in
cited chunk; G5 forbidden phrases (HAR-003); G6 refusal consistency; G7 disclaimer appended + verified;
G8 abstain below threshold; G9 redactor re-run on output; G10 prompt-injection scan of evidence.
