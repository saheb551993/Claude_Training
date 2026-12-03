#!/usr/bin/env python3
"""Stop hook (completion gate). Before Claude finishes: run the static rules audit and the fast tests.
Critical/high findings or failing tests block the stop (exit 2) so Claude must fix them.
Loop protection: if stop_hook_active is true the gate lets the turn end (it never traps the session).
Set HEALTHRAG_SKIP_TESTS=1 to skip the pytest step."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()
sys.path.insert(0, str(ROOT))
AUDIT_LOG = Path(os.environ.get("HEALTHRAG_AUDIT_LOG") or ROOT / "logs" / "claude_dev_audit.jsonl")


def main() -> int:
    data = json.load(sys.stdin)
    from review.audit_chain import append_entry
    from review.rules_engine import at_or_above, scan_project

    def log(verdict: str, detail: str) -> None:
        try:
            append_entry(AUDIT_LOG, {"event": "stop_gate", "verdict": verdict, "detail": detail[:200], "session": data.get("session_id", "")})
        except Exception:  # logger fails open
            print("stop_gate: audit write failed", file=sys.stderr)

    if data.get("stop_hook_active"):
        log("allowed", "stop_hook_active: loop protection")
        return 0
    problems: list[str] = []
    findings = at_or_above(scan_project(ROOT), "high")
    if findings:
        problems.append("static audit: " + "; ".join(f"{f.rule_id} {f.path}:{f.line}" for f in findings[:5]))
    if os.environ.get("HEALTHRAG_SKIP_TESTS") != "1" and (ROOT / "tests").is_dir():
        try:
            p = subprocess.run([sys.executable, "-m", "pytest", "tests/unit", "tests/hooks", "-q", "-x", "--no-header", "-p", "no:cacheprovider"],
                               cwd=ROOT, capture_output=True, text=True, timeout=150)
            if p.returncode != 0:
                problems.append("tests failed:\n" + "\n".join((p.stdout + p.stderr).strip().splitlines()[-8:]))
        except subprocess.TimeoutExpired:
            problems.append("tests timed out (150s)")
    if problems:
        log("blocked", " | ".join(problems)[:200])
        print("Completion gate: fix before finishing.\n" + "\n".join(problems), file=sys.stderr)
        return 2
    log("passed", "audit clean, tests green")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # a crashed gate must not trap the session; failure is visible on stderr
        print(f"stop_gate internal error ({type(exc).__name__}); not blocking", file=sys.stderr)
        sys.exit(0)
