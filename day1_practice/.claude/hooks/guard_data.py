#!/usr/bin/env python3
"""PreToolUse guard: protect the local DB and dev audit log from edits/deletes. Exit 2 = block.

Narrow by design: file-edit tools are blocked only for the two protected paths; Bash is blocked
only when the command mentions a protected path AND is not a plain read-only command.
"""
import json
import re
import sys

PROTECTED_PATH = re.compile(r"(^|/)data/(tracker\.db|dev_audit\.log)$")
MENTIONS = re.compile(r"data/(tracker\.db|dev_audit\.log)")
READ_ONLY = {"ls", "stat", "cat", "head", "tail", "wc", "grep", "file", "du"}
WRITE_SYNTAX = re.compile(r">|\btee\b|\|\s*(sh|bash)\b|;|&&|\|\|")


def blocked(payload: dict) -> bool:
    tool, ti = payload.get("tool_name"), payload.get("tool_input") or {}
    if tool == "Bash":
        cmd = ti.get("command", "")
        if not MENTIONS.search(cmd):
            return False
        words = cmd.split()
        return not (words and words[0] in READ_ONLY and not WRITE_SYNTAX.search(cmd))
    return bool(PROTECTED_PATH.search(ti.get("file_path") or ti.get("notebook_path") or ""))


if __name__ == "__main__":
    if blocked(json.load(sys.stdin)):
        print("Blocked: data/tracker.db and data/dev_audit.log are audit evidence; do not edit or delete them.",
              file=sys.stderr)
        sys.exit(2)
