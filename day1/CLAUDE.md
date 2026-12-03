# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Layout

`day1/` is a container, not a project. It holds two independent Python codebases, each with its own nested git repo and its own `.claude/` config (hooks, skills). Work inside one project directory at a time (`cd` into it so `${CLAUDE_PROJECT_DIR}` and the relative `.claude/audit/` paths in hooks resolve correctly).

There is no build system, linter, or dependency manifest. The only tests are in project one.

- `project-one-payments-api/` — payments fees and settlement (regulated money code)
- `project-two-claims-api/` — insurance claim intake schema (PII-sensitive)

## Commands

Project one (pytest; run from inside `project-one-payments-api/` because tests import `from src.fees import ...`):

```
cd project-one-payments-api
python -m pytest                              # all tests
python -m pytest tests/test_fees.py::test_fee_rounds_half_up   # single test
```

Project two has no tests yet.

## Project one: payments-api

- `src/fees.py` — `interchange_fee` implements the UniPay spec (1.10% + Rs 2.50 flat, `ROUND_HALF_UP` to 2 decimals) using `Decimal`. Keep money math in `Decimal`; do not switch to float arithmetic. Inputs go through `Decimal(str(amount))`.
- `src/settlement/rules.py` — settlement window by region (`IN` → T+1, otherwise T+2).
- `src/legacy/settlement_core.py` — **frozen module**. Edits require a change ticket matching `AUD-\d+` (e.g. `AUD-114`).

Enforced by hooks in `.claude/settings.json`:
- PreToolUse (`block_legacy_without_ticket.py`): denies Edit/Write/MultiEdit touching `src/legacy` unless an `AUD-<n>` ticket appears in the tool input (so include the ticket in the edit, e.g. in the header comment).
- PostToolUse (`audit_file_change.py`): appends every file edit to `.claude/audit/file_changes.jsonl`. Don't hand-edit or delete this audit log.

Skills: `payment-risk-review` (rounding, idempotency, duplicate payments, audit logs, boundary tests; returns a fix plan before editing) and `settlement-guard` (scoped to `src/settlement/**`; requires a settlement impact note, per-region tests, and rollback-risk explanation before editing).

## Project two: claims-api

- `src/claim_schema.py` — `REQUIRED_FIELDS` and `ALLOWED_TYPES` (`hospitalization`, `day_care`, `reimbursement`, `other`). Amounts are INR (`amount_inr`).

Enforced by hooks in `.claude/settings.json`:
- PostToolUse (`warn_pii_terms.py`): when an edit mentions "email" or "phone", warns and logs to `.claude/audit/pii_warnings.log`.

Skills: `claim-schema-check` (required fields, enums, null handling, confidence field, human-review triggers, never invent claim values) and `pii-guard` (scoped to `src/**`; no raw emails, phone numbers, or policy numbers in logs, error messages, or whole-object dumps — mask or use claim IDs instead).
