import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parent.parent / ".claude" / "hooks"


def run(script, payload, env=None):
    return subprocess.run([sys.executable, "-I", str(HOOKS / script)], input=json.dumps(payload),
                          capture_output=True, text=True, env=env)


def bash(cmd):
    return {"tool_name": "Bash", "tool_input": {"command": cmd}}


@pytest.mark.parametrize("payload", [
    bash("rm data/tracker.db"),
    bash("cp x data/tracker.db"),
    bash("tee data/tracker.db"),
    bash('sqlite3 data/tracker.db "DROP TRIGGER audit_no_update"'),
    bash("python -c \"open('data/dev_audit.log','w')\""),
    bash("echo x > data/dev_audit.log"),
    bash("cat data/tracker.db; rm data/tracker.db"),
    {"tool_name": "Write", "tool_input": {"file_path": "/abs/data/tracker.db"}},
    {"tool_name": "Edit", "tool_input": {"file_path": "/abs/data/dev_audit.log"}},
    {"tool_name": "NotebookEdit", "tool_input": {"notebook_path": "/abs/data/tracker.db"}},
])
def test_guard_blocks(payload):
    assert run("guard_data.py", payload).returncode == 2


@pytest.mark.parametrize("payload", [
    bash("ls data/"),
    bash("tail -n 5 data/dev_audit.log"),
    bash("python -m pytest -q"),
    bash("streamlit run app/main.py"),
    {"tool_name": "Edit", "tool_input": {"file_path": "/abs/app/main.py"}},
])
def test_guard_allows_ordinary_work(payload):
    assert run("guard_data.py", payload).returncode == 0


def test_log_hook_records_path_only(tmp_path):
    payload = {"tool_name": "Write", "tool_input": {"file_path": "/x/app/main.py", "content": "SENTINEL-TEXT"},
               "tool_response": {"output": "SENTINEL-TEXT"}}
    env = {"CLAUDE_PROJECT_DIR": str(tmp_path)}
    assert run("log_edit.py", payload, env).returncode == 0
    line = (tmp_path / "data" / "dev_audit.log").read_text().strip()
    assert "SENTINEL-TEXT" not in line and line.endswith("Write /x/app/main.py")
