import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUARD = ROOT / ".claude" / "hooks" / "prompt_guard.py"
FAKE_KEY = "sk-or-v1-" + "0a1b2c3d" * 4


def run(prompt, tmp_path):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=str(ROOT), HEALTHRAG_AUDIT_LOG=str(tmp_path / "a.jsonl"))
    return subprocess.run([sys.executable, str(GUARD)], input=json.dumps({"prompt": prompt, "session_id": "t"}),
                          capture_output=True, text=True, env=env, timeout=30)


def test_pasted_key_is_blocked_and_not_echoed(tmp_path):
    r = run(f"my key is {FAKE_KEY}", tmp_path)
    assert r.returncode == 2 and "SEC-001" in r.stderr and FAKE_KEY not in r.stderr
    assert FAKE_KEY not in (tmp_path / "a.jsonl").read_text()


def test_normal_prompt_passes(tmp_path):
    assert run("please build the chunker with sk-or-v1-... style keys excluded", tmp_path).returncode == 0
