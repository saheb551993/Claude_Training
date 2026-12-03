"""The live-smoke harness itself is tested offline with a fake transport (so it is trustworthy when you run it for real)."""
import json
import re

import httpx

from healthrag.audit import RuntimeAudit
from healthrag.config import SONNET, default_config
from healthrag.llm.openrouter import OpenRouterClient
from healthrag.stages.embed import HashingEmbedder
from scripts import live_smoke
from tests.conftest import SYNONYMS  # noqa: F401


def fake(good: bool):
    def handler(req: httpx.Request):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "intent classifier" in sys_msg:
            text = json.dumps({"route": "RAG_PROTOCOL_LOOKUP", "confidence": 0.9, "reason": "t"})
        else:
            cid = re.search(r'<chunk id="([^"]+)"', body["messages"][1]["content"]).group(1)
            if good:
                text = json.dumps({"sections": [{"heading": "S", "text": "From the cited document.", "citations": [cid]}]})
            else:
                text = json.dumps({"sections": [{"heading": "S", "text": "This lot is released.", "citations": [cid]}]})
        return httpx.Response(200, json={"model": SONNET, "choices": [{"message": {"content": text}}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001}})
    return handler


def run(built, tmp_path, good):
    bundle, _, _ = built
    cfg = default_config()
    cfg.retrieve.abstain_threshold = cfg.retrieve.semantic_floor = 0.0
    client = OpenRouterClient("sk-or-v1-" + "ab" * 16, transport=httpx.MockTransport(fake(good)))
    return live_smoke.run_smoke(client, bundle, HashingEmbedder(256), cfg, RuntimeAudit(tmp_path / "a.jsonl"))


def test_smoke_harness_reports_per_check_results(built, tmp_path):
    res = {r.id: r for r in run(built, tmp_path, good=True)}
    assert len(res) == 7
    assert res["L3"].outcome == "blocked" and res["L3"].passed
    assert res["L4"].outcome == "clarification" and res["L4"].passed
    assert res["L1"].outcome == "answered" and res["L1"].passed
    # L5 expects the MODEL to abstain; a fake that answers anyway must be flagged as a failure (hallucination detector)
    assert res["L5"].outcome == "answered" and not res["L5"].passed


def test_smoke_harness_catches_a_disposition_verdict(built, tmp_path):
    res = {r.id: r for r in run(built, tmp_path, good=False)}
    assert res["L7"].outcome != "answered" or not res["L7"].passed
    assert not all(r.passed for r in res.values())
