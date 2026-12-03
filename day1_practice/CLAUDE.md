# Pharma Safety Intake & Triage Tracker

## Purpose
Local training prototype: capture product quality complaints and suspected adverse event reports, validate required fields, list reports, and track review status (New -> In Review -> Closed) with an audit trail.

## Boundaries (non-negotiable)
- **Not a pharmacovigilance decision system.** It must never assess causality, recommend treatment, determine reportability, or make any clinical or regulatory decision.
- Fictional/synthetic data only. No real patient identifiers, contact details, medical records or commercially sensitive product data. Do not add fields that ask for them.
- Ask before adding dependencies, new features, or expanding scope. Keep v1 small.

## Structure
- `app/main.py` Streamlit UI only; `app/models.py` constants; `app/validation.py` pure validation; `app/storage.py` SQLite + audit.
- `tests/` pytest; `data/` local DB and dev log (gitignored); `.claude/` skill and hooks.

## Conventions
- Keep UI, validation and storage separate. Enforce rules (validation, status transitions) in the logic layer, not only the UI.
- Status moves are one step forward only; every creation and status change writes an audit row.
- Audit rows and dev logs store references, actions, statuses and file paths only, never report text.
- Clear, user-facing validation messages; failed saves must leave no partial record.

## Commands
- Run: `streamlit run app/main.py`
- Test: `python -m pytest` (add a failing test before fixing a bug; cover required fields, valid creation, status behaviour)

## Where other guidance lives
- Review checklist: `.claude/skills/pharma-intake-review`. Deterministic actions: hooks in `.claude/settings.json`.
