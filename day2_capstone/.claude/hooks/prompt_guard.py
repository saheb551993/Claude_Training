#!/usr/bin/env python3
"""UserPromptSubmit guard (fails CLOSED): blocks prompts that contain a pasted API key or
high-confidence PHI so they never reach the model. Exit 2 blocks and erases the prompt.
Only rule ids are reported; the matched text is never echoed or stored.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()
sys.path.insert(0, str(ROOT))
AUDIT_LOG = Path(os.environ.get("HEALTHRAG_AUDIT_LOG") or ROOT / "logs" / "claude_dev_audit.jsonl")


def main() -> None:
    data = json.load(sys.stdin)
    prompt = data.get("prompt", "")
    from review.rules_engine import load_rules, scan_text

    rs = load_rules(ROOT)
    findings = scan_text(rs, "<prompt>", prompt, severities={"critical"})
    if not findings:
        return
    ids = sorted({f.rule_id for f in findings})
    try:
        from review.audit_chain import append_entry

        append_entry(AUDIT_LOG, {"event": "prompt_guard", "verdict": "blocked", "rules": ids,
                                 "session": data.get("session_id", "")})
    except Exception:
        pass
    print(f"Prompt blocked ({', '.join(ids)}): it appears to contain a secret or PHI. "
          "Enter API keys only in the Streamlit sidebar, and use SYNTHETIC data.", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(f"prompt_guard internal error ({type(exc).__name__}); failing closed", file=sys.stderr)
        sys.exit(2)
