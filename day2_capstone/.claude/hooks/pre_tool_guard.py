#!/usr/bin/env python3
"""PreToolUse Security & PHI Guard (fails CLOSED).

Intercepts Write / Edit / MultiEdit / Bash. Blocks (exit 2, reason on stderr):
  * hardcoded OpenRouter keys (sk-or-v1-...) and other critical rule hits (SEC-*, PHI-*)
  * unredacted PHI patterns (SYNTHETIC-marked fixtures/corpus are allowlisted)
  * destructive database operations (DROP, delete_collection, rm -rf on protected dirs, ...)
  * writes to the append-only dev audit log
Asks the user (permissionDecision=ask) before touching governance files (hooks, settings.json).

Findings never echo the matched content, only rule id, path and line.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()
sys.path.insert(0, str(ROOT))

AUDIT_LOG = Path(os.environ.get("HEALTHRAG_AUDIT_LOG") or ROOT / "logs" / "claude_dev_audit.jsonl")

DESTRUCTIVE_BASH = [
    (r"(?i)\bdrop\s+(?:table|database|schema|index)\b", "DB-001", "destructive SQL (DROP)"),
    (r"(?i)\btruncate\s+table\b", "DB-001", "destructive SQL (TRUNCATE)"),
    (r"(?i)\bdelete\s+from\s+\w+\s*(?:;|$)", "DB-001", "unqualified DELETE FROM"),
    (r"(?i)\bdelete_collection\b|\.reset\(\s*\)|\bshutil\.rmtree\(", "DB-002", "vector-store wipe / rmtree"),
    (r"\brm\s+(?:-[a-zA-Z]*\s+)*[^|;&]*(?:\blogs\b|\.claude\b|data/corpus|data/synonyms|\.git\b)", "DB-003", "rm on protected directory"),
    (r"(?:>|>>|\btee\b|\btruncate\b|\bmv\b|\bcp\b|\bsed\s+-i|\brm\b|\bdd\b|\bln\b|\bchmod\b|\bshred\b)[^\n;&|]*\blogs/", "GOV-001", "modifying files under logs/ (audit trail)"),
    (r"\bfind\b[^\n]*\blogs\b[^\n]*(?:-delete|-exec)", "GOV-001", "deleting under logs/"),
    (r"\bpython[0-9.]*\s+-c\b[^\n]*\blogs\b", "GOV-001", "python one-liner touching logs/"),
    (r"(?i)\b(?:cat|head|tail|less|more|grep|sed|awk|strings|xxd|od|base64|cut|source)\b[^\n|;&]*\.env\b", "SEC-009", "reading .env secrets"),
    (r"(?i)\b(?:env|printenv|set|export|declare)\b[^\n]*\|[^\n]*(?:openrouter|api[_-]?key|secret)", "SEC-009", "listing env secrets"),
    (r"(?i)\bprintenv\b[^|;&]*OPENROUTER|\becho\s+[^|;&]*\$\{?[A-Z_]*OPENROUTER", "SEC-009", "printing secrets/env key"),
]
GOVERNANCE_PATHS = (".claude/hooks/", ".claude/settings.json", ".githooks/", ".claude/skills/", ".claude/agents/", ".claude/commands/",
                    "review/rules_engine.py", "review/audit_chain.py", "review/static_checks.py")
GOVERNANCE_BASH = re.compile(r"(?:>|>>|\btee\b|\bsed\s+-i|\bmv\b|\brm\b|\bcp\b)\s*[^|;&]*(?:\.claude/(?:hooks|settings|agents|commands|skills)|\.githooks|review/(?:rules_engine|audit_chain|static_checks))")


def _rel(file_path: str) -> str:
    p = Path(file_path)
    if not p.is_absolute():
        p = ROOT / p
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _audit(entry: dict) -> None:
    try:
        from review.audit_chain import append_entry

        append_entry(AUDIT_LOG, entry)
    except Exception:  # logger fails open; verdict is unaffected
        pass


def _deny(reason: str, tool: str, target: str, rule_ids: list[str], session: str) -> None:
    _audit({"event": "pre_tool_guard", "verdict": "blocked", "tool": tool, "target": target,
            "rules": sorted(set(rule_ids)), "session": session})
    print(f"BLOCKED by pre_tool_guard: {reason}", file=sys.stderr)
    sys.exit(2)


def _ask(reason: str) -> None:
    out = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "ask",
                                  "permissionDecisionReason": reason}}
    print(json.dumps(out))
    sys.exit(0)


def _proposed_text(tool: str, ti: dict) -> list[tuple[str, str]]:
    """(rel_path, text) pairs of content about to be written."""
    if tool == "NotebookEdit":
        return [(_rel(ti.get("notebook_path", "")), ti.get("new_source", ""))]
    if tool == "Write":
        return [(_rel(ti.get("file_path", "")), ti.get("content", ""))]
    if tool == "Edit":
        return [(_rel(ti.get("file_path", "")), ti.get("new_string", ""))]
    if tool == "MultiEdit":
        rel = _rel(ti.get("file_path", ""))
        return [(rel, e.get("new_string", "")) for e in ti.get("edits", [])]
    return []


def main() -> None:
    data = json.load(sys.stdin)
    tool = data.get("tool_name", "")
    ti = data.get("tool_input", {}) or {}
    session = data.get("session_id", "")

    from review.rules_engine import load_rules, scan_text

    rs = load_rules(ROOT)
    if not rs.rules:
        _deny("no rules loaded (skills/rules missing) - failing closed", tool, "-", ["SYS-001"], session)

    if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        rel = _rel(ti.get("file_path", "") or ti.get("notebook_path", ""))
        if rel.startswith("logs/"):
            _deny(f"{rel} is append-only/audit territory; not writable by tools", tool, rel, ["GOV-001"], session)
        marker_text = None
        existing = ROOT / rel
        if tool not in ("Write",) and existing.is_file():
            try:
                marker_text = existing.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                marker_text = None
        findings = []
        for path, text in _proposed_text(tool, ti):
            mt = (marker_text or "") + "\n" + text if marker_text is not None else None
            findings += scan_text(rs, path, text, severities={"critical", "high"}, marker_text=mt)
        if findings:
            lines = "; ".join(f"{f.rule_id} {f.path}:{f.line} ({f.message})" for f in findings[:6])
            _deny(f"{len(findings)} critical/high finding(s): {lines}. Fix: {findings[0].fix}",
                  tool, rel, [f.rule_id for f in findings], session)
        if any(rel.startswith(g) or rel == g.rstrip("/") for g in GOVERNANCE_PATHS):
            _audit({"event": "pre_tool_guard", "verdict": "ask", "tool": tool, "target": rel, "session": session})
            _ask(f"{rel} is a governance file (hooks/settings/skills). Confirm this change is intended.")

    elif tool == "Bash":
        cmd = ti.get("command", "")
        findings = scan_text(rs, "<bash>", cmd, severities={"critical"})
        if findings:
            _deny("command contains " + ", ".join(sorted({f.rule_id for f in findings})) + " pattern(s) (secret/PHI)",
                  tool, "<bash>", [f.rule_id for f in findings], session)
        for pattern, rid, why in DESTRUCTIVE_BASH:
            if re.search(pattern, cmd):
                _deny(f"{why}. Fix the cause instead of bypassing a control.", tool, "<bash>", [rid], session)
        if GOVERNANCE_BASH.search(cmd):
            _audit({"event": "pre_tool_guard", "verdict": "ask", "tool": tool, "target": "<governance>", "session": session})
            _ask("Command modifies governance files (hooks/settings). Confirm this is intended.")

    sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # fail CLOSED
        print(f"BLOCKED by pre_tool_guard: internal error ({type(exc).__name__}); failing closed", file=sys.stderr)
        sys.exit(2)
