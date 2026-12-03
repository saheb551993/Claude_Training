---
name: pharma-intake-review
description: Use when reviewing the pharma safety intake app - intake forms, report validation, status transitions, or audit records. Produces prioritised findings and suggested tests. Review only; makes no clinical, causality or reportability judgments.
---

# Pharma intake review

Review the code against this checklist. Report prioritised findings (High/Medium/Low) with file:line and a suggested test for each. Do not edit files unless asked. Never judge causality, seriousness, reportability or treatment.

1. **Data minimisation** - no patient names, contact details, DOB, IDs or medical records collected or stored; audit/logs hold references, statuses, timestamps only.
2. **Required fields** - common fields plus AE-only fields (event description, onset date) enforced per report type, in the logic layer as well as the UI.
3. **Fictional data** - UI warns to use fictional data; examples/tests use synthetic values only.
4. **Validation** - clear, specific messages; dates checked (not future, onset not after received); length limits; whitespace-only rejected.
5. **Error handling** - failed saves show a message and leave no partial record; invalid status changes are rejected visibly.
6. **Auditability** - every creation and status change recorded with timestamp, ref, from/to status; no free text; no update/delete path for audit rows.
7. **Status workflow** - only New -> In Review -> Closed, explicit and visible, no skipping or reopening.
8. **Tests** - cover each item above; list gaps as suggested tests.
9. **Scope boundary** - flag any feature that drifts into clinical or regulatory decision-making.
