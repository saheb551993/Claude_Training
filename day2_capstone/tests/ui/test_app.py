"""Drive the real app headlessly with Streamlit's AppTest (no browser, no network, isolated audit/index dirs)."""
import json
import os

import pytest
from streamlit.testing.v1 import AppTest

KEY = "sk-or-v1-" + "c0ffee11" * 4


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("HEALTHRAG_RUNTIME_AUDIT", str(tmp_path / "runtime_audit.jsonl"))
    monkeypatch.setenv("HEALTHRAG_INDEX_DIR", str(tmp_path / "index"))
    at = AppTest.from_file(str(__import__("pathlib").Path(__file__).resolve().parents[2] / "app.py"), default_timeout=120)
    at.run()
    return at


def test_app_starts_without_exceptions_and_has_four_tabs(app):
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Triage & Grounded Chat", "6-Stage X-Ray", "Code-Review & Debug", "Governance Audit Log"]


def test_api_key_input_is_masked_and_empty_by_default(app):
    key_inputs = [t for t in app.sidebar.text_input if t.label == "OpenRouter API Key"]
    assert len(key_inputs) == 1
    assert key_inputs[0].proto.type == 1, "must be a password input (proto TextInput.Type.PASSWORD)"
    assert key_inputs[0].value == ""


def test_sidebar_has_model_selectors_and_all_six_stage_controls(app):
    labels = [s.label for s in app.sidebar.selectbox]
    assert "Triage model" in labels and "Synthesis generator model" in labels
    exp = [e.label for e in app.sidebar.expander]
    for stage in ("1 · Normalization", "2 · Chunking", "3 · Embedding", "4 · Index", "5 · Retrieval & rerank", "6 · Generation & validation"):
        assert stage in exp
    btns = [b.label for b in app.sidebar.button]
    assert {"Test connection", "Load synthetic corpus", "Build / Rebuild Index"} <= set(btns)


def test_only_sonnet_5_5_is_offered_for_both_models(app):
    for label in ("Triage model", "Synthesis generator model"):
        sb = [s for s in app.sidebar.selectbox if s.label == label][0]
        assert list(sb.options) == ["anthropic/claude-sonnet-5.5"] and sb.value == "anthropic/claude-sonnet-5.5"
    assert any("does not accept `temperature`" in w.value for w in app.sidebar.warning), "determinism caveat must be shown"


def test_key_is_kept_only_in_session_state_never_in_audit_or_rendered_text(app, tmp_path):
    key = [t for t in app.sidebar.text_input if t.label == "OpenRouter API Key"][0]
    key.set_value(KEY).run()
    assert app.session_state["api_key"] == KEY
    app.chat_input[0].set_value("Hello").run()
    assert not app.exception
    blob = json.dumps([str(m.value) for m in app.markdown]) + (tmp_path / "runtime_audit.jsonl").read_text()
    assert KEY not in blob


def test_chat_greeting_boundary_and_clarification_work_without_a_key_or_index(app):
    app.chat_input[0].set_value("Hello").run()
    assert not app.exception and any("DIRECT_GREETING" in m.value for m in app.markdown)
    app.chat_input[0].set_value("My patient has a rash and fever, what is the diagnosis?").run()
    assert any("CLINICAL_BOUNDARY_BLOCK" in m.value for m in app.markdown)
    assert any("can't help with diagnosing" in e.value for e in app.error)
    app.chat_input[0].set_value("What is the pH tolerance for the batch?").run()
    assert any("CLARIFICATION_NEEDED" in m.value for m in app.markdown)


def test_rag_question_without_index_explains_how_to_build_it(app):
    app.chat_input[0].set_value("What is the dosing schedule in PRT-VX200-P3-001?").run()
    assert not app.exception
    assert any("index has not been built" in w.value for w in app.warning)


def test_phi_status_badge_shows_redaction(app):
    app.chat_input[0].set_value("Patient Jane Doe asked: what is the pH tolerance for the batch?").run()
    assert any("PHI redaction" in m.value and "redacted" in m.value for m in app.markdown)


def test_audit_tab_shows_chain_badge_and_telemetry(app):
    assert any("Dev audit hash chain" in m.value for m in app.markdown)
    assert any("Runtime hash chain" in m.value for m in app.markdown)
    assert {"Queries", "Prompt tokens", "Completion tokens", "Cost (USD)"} <= {m.label for m in app.metric}


def test_code_review_button_runs_audit_and_failure_suite(app):
    [b for b in app.button if b.label == "Run Code-Review Agent Audit"][0].click().run()
    assert not app.exception
    labels = {m.label: m.value for m in app.metric}
    assert labels["Failure cases passed"] == "17/17", labels
    assert labels["Static findings (critical/high)"] == "0"
