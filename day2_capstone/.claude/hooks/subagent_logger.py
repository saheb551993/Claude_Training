#!/usr/bin/env python3
"""SubagentStop hook: record that a subagent (e.g. code-review-agent) finished. Logs metadata only, never the report text.
Logger fails OPEN."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()
sys.path.insert(0, str(ROOT))
AUDIT_LOG = Path(os.environ.get("HEALTHRAG_AUDIT_LOG") or ROOT / "logs" / "claude_dev_audit.jsonl")


def main() -> None:
    data = json.load(sys.stdin)
    report = data.get("last_assistant_message", "") or ""
    from review.audit_chain import append_entry

    append_entry(AUDIT_LOG, {"event": "subagent_stop", "agent_type": data.get("agent_type", ""), "agent_id": data.get("agent_id", ""),
                             "report_chars": len(report), "report_sha256": hashlib.sha256(report.encode()).hexdigest()[:16],
                             "session": data.get("session_id", "")})


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"subagent_logger: {type(exc).__name__}", file=sys.stderr)
    sys.exit(0)
