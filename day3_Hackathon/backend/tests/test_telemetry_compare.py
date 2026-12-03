import warnings

import pytest

warnings.filterwarnings("ignore")


def _fake_result(engine, total=100.0):
    return {"engine": engine, "answer": f"{engine} answer\n\n---\n*Estimated Output Tokens: ~5 tokens*", "sources": [{"doc_id": "X"}],
            "timings_ms": {"retrieval": 10.0, "graph": 0.0, "llm": total - 10, "total": total}, "usage": {"output_tokens": 7},
            "loops": 0, "retrieved": []}


def test_ground_truth_matches_test_questions_case_and_punctuation_insensitive():
    from app.groundtruth import facts_for
    assert "INR 5,00,000" in facts_for("what is the TDS rate under section 194Z and the original payment threshold")
    assert facts_for("an unrelated free-form question") is None


def test_record_without_judge_has_latency_but_no_faithfulness_or_recall():
    from app import telemetry
    rec = telemetry.record("free form question", _fake_result("graph"), "tax", judge=False)
    assert rec["faithfulness"] is None and rec["rcr"] is None and rec["timings_ms"]["total"] == 100.0
    assert telemetry.snapshot()["last"]["id"] == rec["id"]


def test_record_background_faithfulness_resolves_from_pending(monkeypatch):
    import time

    from app import telemetry
    monkeypatch.setattr(telemetry, "faithfulness", lambda a, c: 0.9)
    rec = telemetry.record("another free form question", _fake_result("hyde"), "tax", judge=True)
    assert rec["faithfulness"] in ("pending", 0.9)
    for _ in range(50):
        if rec["faithfulness"] != "pending":
            break
        time.sleep(0.1)
    assert rec["faithfulness"] == 0.9


def test_faithfulness_judge_failure_is_reported_not_crashing(monkeypatch):
    import time

    from app import telemetry
    monkeypatch.setattr(telemetry, "faithfulness", lambda a, c: None)
    rec = telemetry.record("yet another question", _fake_result("standard"), "tax", judge=True)
    for _ in range(50):
        if rec["faithfulness"] != "pending":
            break
        time.sleep(0.1)
    assert rec["faithfulness"] == "error"


def test_compare_runs_all_three_scores_each_and_summarises(monkeypatch, tmp_path):
    import app.compare as cmp
    totals = {"standard": 300.0, "hyde": 900.0, "graph": 500.0}
    monkeypatch.setattr(cmp, "run_engine", lambda e, q, a, r: _fake_result(e, totals[e]))
    scores = {"standard": 0.8, "hyde": 0.9, "graph": 0.9}
    monkeypatch.setattr(cmp, "faithfulness", lambda ans, ids: scores[ans.split()[0]])
    monkeypatch.setattr(cmp, "retrieval_context_recall", lambda exp, ids: 1.0)
    monkeypatch.setenv("INDEX_DIR", str(tmp_path))
    from app import groundtruth
    groundtruth.put("any question", ["a fact"])
    out = cmp.compare("any question", "tax")
    assert set(out["results"]) == {"standard", "hyde", "graph"}
    assert out["summary"]["fastest"] == ["standard"] and sorted(out["summary"]["most_faithful"]) == ["graph", "hyde"]
    assert out["ground_truth_source"] == "you" and out["results"]["graph"]["rcr"] == 1.0


def test_compare_without_ground_truth_gives_no_recall_and_survives_an_engine_error(monkeypatch, tmp_path):
    monkeypatch.setenv("INDEX_DIR", str(tmp_path))
    import app.compare as cmp

    def run(e, q, a, r):
        if e == "hyde":
            raise RuntimeError("llm down")
        return _fake_result(e)
    monkeypatch.setattr(cmp, "run_engine", run)
    monkeypatch.setattr(cmp, "faithfulness", lambda a, i: 1.0)
    out = cmp.compare("free form question with no truth", "tax")
    assert out["ground_truth"] is None and out["results"]["standard"]["rcr"] is None
    assert "llm down" in out["results"]["hyde"]["error"] and "error" not in out["results"]["graph"]


def test_api_settings_validation_and_roundtrip(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("INDEX_DIR", str(tmp_path))
    from app.main import app
    c = TestClient(app)
    assert c.put("/api/settings", json={"top_k_standard": 0}).status_code == 422
    r = c.put("/api/settings", json={"top_k_standard": 4, "chunk_size": 300, "chunk_overlap": 30})
    assert r.status_code == 200 and r.json()["runtime"]["top_k_standard"] == 4 and r.json()["needs_reindex"] is True
    assert c.get("/api/settings").json()["limits"]["top_k_graph"] == [1, 15]
