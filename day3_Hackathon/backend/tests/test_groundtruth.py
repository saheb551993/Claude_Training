import warnings

import pytest

warnings.filterwarnings("ignore")


@pytest.fixture()
def gt(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_DIR", str(tmp_path))
    from app import groundtruth, telemetry
    telemetry._HISTORY.clear()
    return groundtruth


def _result(retrieved):
    return {"engine": "graph", "answer": "a", "sources": [{"doc_id": "X"}], "timings_ms": {"total": 1.0}, "usage": {}, "retrieved": retrieved}


def test_test_questions_have_builtin_ground_truth(gt):
    facts, source = gt.lookup("Does the tax demand raised against Zenith Components trigger the MAC clause in the Project Falcon SPA, and is it recoverable under the indemnity?")
    assert source == "test set" and "INR 50 lakh" in facts


def test_free_form_question_has_none_until_user_provides_it(gt):
    assert gt.lookup("Some brand new question") == ([], None)
    gt.put("Some brand new question", ["  fact one ", "fact one", "", "fact two"])
    facts, source = gt.lookup("some BRAND new question?")
    assert source == "you" and facts == ["fact one", "fact two"]   # trimmed, de-duplicated, case/punctuation-insensitive match


def test_empty_facts_remove_user_ground_truth(gt):
    gt.put("Temp question here", ["x"]); gt.put("Temp question here", [])
    assert gt.lookup("Temp question here") == ([], None) and gt.saved() == []


def test_test_question_ground_truth_cannot_be_overridden(gt):
    with pytest.raises(PermissionError):
        gt.put("What is the TDS rate under Section 194Z and the original payment threshold?", ["wrong"])


def test_record_has_no_recall_without_ground_truth_then_rescore_adds_it(gt, monkeypatch):
    from app import telemetry
    monkeypatch.setattr(telemetry, "retrieval_context_recall", lambda facts, ids: 0.5)
    rec = telemetry.record("A free form question", _result(["c1"]), "tax", judge=False)
    assert rec["rcr"] is None and rec["rcr_basis"] is None
    gt.put("A free form question", ["a fact", "another"])
    assert telemetry.rescore("A free form question") == 1
    assert rec["rcr"] == 0.5 and rec["rcr_basis"] == "you"
    gt.put("A free form question", []); telemetry.rescore("A free form question")
    assert rec["rcr"] is None


def test_record_uses_builtin_ground_truth_for_test_questions(gt, monkeypatch):
    from app import telemetry
    seen = {}
    monkeypatch.setattr(telemetry, "retrieval_context_recall", lambda facts, ids: seen.setdefault("facts", facts) and 1.0)
    rec = telemetry.record("What did the 57th GST Council decide about the e-invoicing turnover threshold?", _result(["c1"]), "tax", judge=False)
    assert rec["rcr"] == 1.0 and rec["rcr_basis"] == "test set" and "INR 5 crore" in seen["facts"]


def test_snapshot_hides_internal_fields(gt):
    from app import telemetry
    telemetry.record("Another free form question", _result(["c1"]), "tax", judge=False)
    assert not any(k.startswith("_") for k in telemetry.snapshot()["last"])


def test_api_ground_truth_roundtrip_and_test_question_conflict(gt):
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    assert c.get("/api/ground-truth", params={"question": "Some api question"}).json()["source"] is None
    r = c.put("/api/ground-truth", json={"question": "Some api question", "facts": ["f1", "f2"]})
    assert r.status_code == 200 and r.json()["facts"] == ["f1", "f2"]
    assert c.get("/api/ground-truth", params={"question": "Some api question"}).json()["source"] == "you"
    assert c.put("/api/ground-truth", json={"question": "What is the TDS rate under Section 194Z and the original payment threshold?", "facts": ["x"]}).status_code == 409
