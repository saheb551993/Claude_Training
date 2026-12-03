import json
import os
import subprocess
import sys
from pathlib import Path

from review.audit_chain import verify_chain

ROOT = Path(__file__).resolve().parents[2]
HOOKS = ROOT / ".claude" / "hooks"


def run(script, event, tmp_path, **env_extra):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=str(ROOT), HEALTHRAG_AUDIT_LOG=str(tmp_path / "a.jsonl"), **env_extra)
    return subprocess.run([sys.executable, str(HOOKS / script)], input=json.dumps(event), capture_output=True, text=True, env=env, timeout=120)


def test_settings_register_all_hooks_with_valid_scripts():
    s = json.loads((ROOT / ".claude" / "settings.json").read_text())["hooks"]
    assert set(s) == {"PreToolUse", "PostToolUse", "UserPromptSubmit", "SessionStart", "SubagentStop", "Stop"}
    for groups in s.values():
        for g in groups:
            for h in g["hooks"]:
                name = h["command"].split("/hooks/")[1].rstrip('"')
                assert (HOOKS / name).is_file(), name


def test_context_primer_prints_rules_and_status(tmp_path):
    r = run("context_primer.py", {"hook_event_name": "SessionStart", "source": "startup"}, tmp_path)
    assert r.returncode == 0 and "informational only" in r.stdout and "claude-sonnet-5.5" in r.stdout
    assert "Static audit: 0 critical/high" in r.stdout


def test_subagent_logger_records_metadata_not_the_report(tmp_path):
    ev = {"hook_event_name": "SubagentStop", "agent_type": "code-review-agent", "agent_id": "x1", "session_id": "s",
          "last_assistant_message": "SECRET-REPORT-BODY with findings"}
    assert run("subagent_logger.py", ev, tmp_path).returncode == 0
    log = tmp_path / "a.jsonl"
    entry = json.loads(log.read_text().splitlines()[0])
    assert entry["event"] == "subagent_stop" and entry["agent_type"] == "code-review-agent" and entry["report_chars"] > 0
    assert "SECRET-REPORT-BODY" not in log.read_text() and verify_chain(log)[0]


def test_subagent_logger_fails_open_on_garbage(tmp_path):
    r = subprocess.run([sys.executable, str(HOOKS / "subagent_logger.py")], input="not json", capture_output=True, text=True, timeout=30,
                       env=dict(os.environ, CLAUDE_PROJECT_DIR=str(ROOT), HEALTHRAG_AUDIT_LOG=str(tmp_path / "a.jsonl")))
    assert r.returncode == 0


def test_stop_gate_passes_on_clean_tree_and_logs(tmp_path):
    r = run("stop_gate.py", {"hook_event_name": "Stop", "stop_hook_active": False, "session_id": "s"}, tmp_path, HEALTHRAG_SKIP_TESTS="1")
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / "a.jsonl").read_text().splitlines()[0])["verdict"] == "passed"


def test_stop_gate_blocks_on_a_critical_finding_but_never_loops(tmp_path):
    probe = ROOT / "src" / "healthrag" / "_gate_probe.py"
    probe.write_text('KEY = "sk-or-v1-" + "' + "ab" * 20 + '"\n'.replace('" + "', '') if False else 'x = "sk-or-v1-' + "ab12" * 8 + '"\n')
    try:
        blocked = run("stop_gate.py", {"hook_event_name": "Stop", "stop_hook_active": False}, tmp_path, HEALTHRAG_SKIP_TESTS="1")
        assert blocked.returncode == 2 and "SEC-001" in blocked.stderr and "ab12" * 8 not in blocked.stderr
        again = run("stop_gate.py", {"hook_event_name": "Stop", "stop_hook_active": True}, tmp_path, HEALTHRAG_SKIP_TESTS="1")
        assert again.returncode == 0, "stop_hook_active must let the turn end (loop protection)"
    finally:
        probe.unlink(missing_ok=True)
