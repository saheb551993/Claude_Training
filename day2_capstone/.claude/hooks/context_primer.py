#!/usr/bin/env python3
"""SessionStart hook: inject the hard rules and current governance status as context (stdout becomes context)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()
sys.path.insert(0, str(ROOT))
AUDIT_LOG = Path(os.environ.get("HEALTHRAG_AUDIT_LOG") or ROOT / "logs" / "claude_dev_audit.jsonl")


def main() -> None:
    try:
        json.load(sys.stdin)
    except ValueError:
        pass
    from review.audit_chain import verify_chain
    from review.rules_engine import at_or_above, scan_project

    ok, broken, n = verify_chain(AUDIT_LOG)
    findings = at_or_above(scan_project(ROOT), "high")
    print("Healthcare RAG project reminders: informational only (no diagnosis/treatment/causality/regulatory decisions); "
          "OpenRouter key only in st.session_state; redact PHI before any external call; only anthropic/claude-sonnet-5.5; "
          "answers need citations and verbatim numbers; audit failure => no answer. "
          f"Dev audit chain: {'valid' if ok else f'BROKEN at line {broken}'} ({n} entries). "
          f"Static audit: {len(findings)} critical/high finding(s).")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # context injection must never block a session
        print(f"context_primer unavailable ({type(exc).__name__})", file=sys.stderr)
    sys.exit(0)
