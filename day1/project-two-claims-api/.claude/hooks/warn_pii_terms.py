import datetime
import json
import os
import re
import sys

payload = json.load(sys.stdin)
tool_name = payload.get("tool_name", "")
tool_input = payload.get("tool_input", {}) or {}

if tool_name not in ["Edit", "Write", "MultiEdit"]:
    sys.exit(0)

text = json.dumps(tool_input)
matches = sorted({m.lower() for m in re.findall(r"email|phone", text, re.IGNORECASE)})

if not matches:
    sys.exit(0)

file_path = tool_input.get("file_path", "")
message = (
    f"WARNING: edit to {file_path} mentions {', '.join(matches)}. "
    "Make sure raw emails and phone numbers are not logged."
)

os.makedirs(".claude/audit", exist_ok=True)
with open(".claude/audit/pii_warnings.log", "a", encoding="utf-8") as f:
    f.write(f"{datetime.datetime.now(datetime.timezone.utc).isoformat()} {message}\n")

print(message, file=sys.stderr)
print(json.dumps({
    "hookSpecificOutput": {
        "hookEventName": "PostToolUse",
        "additionalContext": message
    }
}))
