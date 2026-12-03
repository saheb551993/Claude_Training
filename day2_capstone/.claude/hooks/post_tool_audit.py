#!/usr/bin/env python3
"""PostToolUse Audit & Test Runner (logger fails OPEN, failing tests are fed back).

After Write/Edit/MultiEdit of a Python file under src/ (or review/):
  1. append a SHA-256 hash-chained entry to logs/claude_dev_audit.jsonl containing ONLY
     timestamp, filename, line delta, tool, test outcome (never file contents / payloads)
  2. run the relevant pytest subset; on failure exit 2 so the summary reaches Claude.
Set HEALTHRAG_SKIP_TESTS=1 to skip the pytest step (used by the hook's own tests).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()
sys.path.insert(0, str(ROOT))
AUDIT_LOG = Path(os.environ.get("HEALTHRAG_AUDIT_LOG") or ROOT / "logs" / "claude_dev_audit.jsonl")
STATE = AUDIT_LOG.parent / ".line_counts.json"
WATCHED = ("src/", "review/")  # python edits here also run the tests
LOGGED = WATCHED + ("app.py", ".claude/", ".githooks/", "scripts/", "data/corpus/", "data/synonyms/", "tests/", "CLAUDE.md", "requirements.txt")
TEST_TIMEOUT_S = 150


def _line_delta(rel: str, file_path: Path) -> tuple[int, int]:
    try:
        count = len(file_path.read_text(encoding="utf-8", errors="ignore").splitlines())
    except OSError:
        return 0, 0
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        state = {}
    delta = count - int(state.get(rel, 0))
    state[rel] = count
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
    except OSError:
        pass
    return delta, count


def _pick_tests(rel: str) -> list[str]:
    stem = Path(rel).stem
    tests = ROOT / "tests"
    if not tests.is_dir():
        return []
    matches = sorted(p.relative_to(ROOT).as_posix() for p in tests.rglob(f"test_{stem}*.py"))
    if matches:
        return matches
    unit = tests / "unit"
    return ["tests/unit"] if unit.is_dir() and any(unit.glob("test_*.py")) else []


def _run_tests(targets: list[str]) -> tuple[str, str]:
    if os.environ.get("HEALTHRAG_SKIP_TESTS") == "1":
        return "skipped", ""
    if not targets:
        return "no_tests", ""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", *targets, "-q", "-x", "--no-header", "-p", "no:cacheprovider"],
            cwd=ROOT, capture_output=True, text=True, timeout=TEST_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return "timeout", f"pytest exceeded {TEST_TIMEOUT_S}s"
    tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
    return ("passed" if proc.returncode == 0 else "failed"), tail


def main() -> None:
    data = json.load(sys.stdin)
    tool = data.get("tool_name", "")
    if tool not in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        return
    ti = data.get("tool_input") or {}
    file_path = Path(ti.get("file_path", "") or ti.get("notebook_path", ""))
    if not file_path.is_absolute():
        file_path = ROOT / file_path
    try:
        rel = file_path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return
    if not rel.startswith(LOGGED):
        return

    delta, count = _line_delta(rel, file_path)
    run_tests = rel.endswith(".py") and rel.startswith(WATCHED)
    result, tail = _run_tests(_pick_tests(rel)) if run_tests else ("n/a", "")
    try:
        from review.audit_chain import append_entry

        append_entry(AUDIT_LOG, {"event": "post_tool_audit", "tool": tool, "file": rel, "line_delta": delta,
                                 "lines": count, "tests": result, "session": data.get("session_id", "")})
    except Exception as exc:  # logger fails open
        print(f"post_tool_audit: audit write failed ({type(exc).__name__})", file=sys.stderr)
    if result in ("failed", "timeout"):
        print(f"pytest {result} after editing {rel}:\n{tail}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # never break the dev loop because the logger crashed
        print(f"post_tool_audit: internal error ({type(exc).__name__})", file=sys.stderr)
        sys.exit(0)
