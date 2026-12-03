import json

from review import run_audit


def test_cli_passes_on_clean_tree_and_emits_json(capsys):
    assert run_audit.main([]) == 0
    assert "RESULT: PASS" in capsys.readouterr().out
    assert run_audit.main(["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["rules"] >= 20 and data["findings"] == []


def test_cli_fails_when_a_critical_finding_exists(tmp_path, monkeypatch, capsys):
    from review import rules_engine

    bad = rules_engine.Finding("SEC-001", "critical", "x.py", 1, "hardcoded key")
    monkeypatch.setattr(run_audit, "scan_project", lambda root, rs: [bad])
    assert run_audit.main([]) == 1
    assert "RESULT: FAIL" in capsys.readouterr().out
    assert run_audit.main(["--fail-on", "low"]) == 1, "a critical finding must fail any threshold"
    mid = rules_engine.Finding("SEC-007", "medium", "x.py", 1, "swallowed")
    monkeypatch.setattr(run_audit, "scan_project", lambda root, rs: [mid])
    assert run_audit.main(["--fail-on", "high"]) == 0 and run_audit.main(["--fail-on", "medium"]) == 1
