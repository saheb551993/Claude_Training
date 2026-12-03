---
name: PII Guard
description: Use when changing files under src. Checks that claim processing does not log raw emails, phone numbers, or policy numbers.
paths: "src/**"
---

# PII Guard

Before finishing any change under src/**, check claim processing code for:
1. Logging calls (print, logging, logger, f-strings passed to them) that include raw email addresses.
2. Logging calls that include raw phone numbers.
3. Logging calls that include raw policy numbers.
4. Exceptions or error messages that embed these values, since they usually end up in logs.
5. Whole-object dumps (e.g. logging a full claim dict or model) that would contain these fields.

If a value must be referenced in a log, require masking or an opaque ID instead
(e.g. `j***@example.com`, last 4 digits only, or a claim ID).

Return a list of findings with file and line, plus the suggested masked or
ID-based replacement. If nothing is found, say so explicitly.
