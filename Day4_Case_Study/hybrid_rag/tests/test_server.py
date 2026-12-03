import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pytest
from fastapi.testclient import TestClient
import server

@pytest.fixture(scope="module")
def c():
    return TestClient(server.app, base_url="http://localhost:8000")

def test_invalid_mode_422(c):
    assert c.post("/api/ask", json={"query": "hi", "mode": "bogus"}).status_code == 422

def test_config_rejects_bad(c):
    assert c.put("/api/config", json={"rerank": {"min_rerank_score": 0}}).status_code == 422
    assert c.put("/api/config", json=[1]).status_code in (400, 422)

def test_cross_origin_blocked(c):
    r = c.put("/api/config", json={}, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403

def test_non_json_blocked(c):
    assert c.post("/api/feedback", content="up=1", headers={"content-type": "text/plain"}).status_code == 415

def test_loadtest_bounds(c):
    for users in ([0], [1000], "x", [1, 2, 3, 4, 5]):
        assert c.post("/api/loadtest", json={"users": users}).status_code == 422

def test_error_event_has_no_raw_exception(c, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "bad")
    from src import config
    monkeypatch.setitem(config.cfg["generation"], "base_url", "http://127.0.0.1:9")
    body = c.post("/api/ask", json={"query": "Is MRI covered under Plan Gold?"}).text
    assert "event: error" in body and "127.0.0.1" not in body and "Traceback" not in body

def test_emergency_stream(c):
    assert "911" in c.post("/api/ask", json={"query": "I have chest pain"}).text

def test_workflow_and_areas(c):
    assert c.get("/api/workflow/hybrid").json()["nodes"][0]["id"] == "router"
    assert len(c.get("/api/areas").json()) == 3
    assert c.get("/api/workflow/bogus").status_code == 422

def test_ask_validates_pipeline_and_area(c):
    assert c.post("/api/ask", json={"query": "hi", "pipeline": "x"}).status_code == 422
    assert c.post("/api/ask", json={"query": "hi", "area": "x"}).status_code == 422

def test_upload_rejects_bad_type(c):
    assert c.post("/api/upload?name=evil.exe", content=b"x").status_code == 415
