#!/usr/bin/env python3
"""PostToolUse hook: append timestamp, tool name and file path to data/dev_audit.log.
Deliberately ignores tool_input content and tool_response (no report text or code is logged)."""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

payload = json.load(sys.stdin)
root = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path(__file__).resolve().parents[2]))
path = (payload.get("tool_input") or {}).get("file_path", "")
log = root / "data" / "dev_audit.log"
log.parent.mkdir(exist_ok=True)
with log.open("a") as f:
    f.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {payload.get('tool_name')} {path}\n")
