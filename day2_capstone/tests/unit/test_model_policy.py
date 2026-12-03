import json

import httpx
import pytest

from healthrag.audit import RuntimeAudit
from healthrag.config import ALLOWED_MODELS, SONNET, default_config
from healthrag.engine import HealthRAGEngine
from healthrag.llm.openrouter import ModelUnavailableError, OpenRouterClient
from healthrag.stages.embed import HashingEmbedder
from healthrag.stages.normalize import SynonymMap
from review.static_checks import config_invariants
from tests.conftest import ROOT, SYNONYMS


def test_sonnet_is_the_only_allowed_model_and_the_default_everywhere():
    cfg = default_config()
    assert ALLOWED_MODELS == (SONNET,) == ("anthropic/claude-sonnet-5.5",)
    assert cfg.triage.model == cfg.generate.model == SONNET and cfg.validate() == []


def test_any_other_model_fails_config_validation():
    cfg = default_config()
    cfg.generate.model = "mistralai/mistral-small-24b-instruct-2501"
    cfg.triage.model = "meta-llama/llama-3.2-3b-instruct"
    problems = cfg.validate()
    assert len([p for p in problems if "Sonnet 5.5 only" in p]) == 2


def test_static_audit_flags_a_policy_violation(tmp_path):
    """Run the audit check against a REAL modified copy of config.py (isolated subprocess: the check re-imports modules)."""
    import shutil
    import subprocess
    import sys

    root = tmp_path / "proj"
    (root / "src" / "healthrag").mkdir(parents=True)
    shutil.copy(ROOT / "src" / "healthrag" / "__init__.py", root / "src" / "healthrag" / "__init__.py")
    cfg_text = (ROOT / "src" / "healthrag" / "config.py").read_text()
    code = ("import sys; sys.path.insert(0, %r)\nfrom review.static_checks import config_invariants\n"
            "import pathlib\nprint([m for _, _, m in config_invariants(pathlib.Path(%r))])") % (str(ROOT), str(root))

    def run(text):
        (root / "src" / "healthrag" / "config.py").write_text(text)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr
        return out.stdout

    assert "Sonnet" not in run(cfg_text), "unmodified config must pass"
    bad = cfg_text.replace("model: str = SONNET", 'model: str = "openai/gpt-4o"')
    assert bad != cfg_text
    assert run(bad).count("violates the Sonnet-5.5-only policy") == 2


def test_call_site_refuses_other_models_without_any_network_call(built, tmp_path):
    bundle, _, _ = built
    calls = []

    def transport(req):
        calls.append(req)
        return httpx.Response(200, json={})

    cfg = default_config()
    cfg.generate.model = "openai/gpt-4o"  # simulate a bypass of config validation
    cfg.retrieve.abstain_threshold = cfg.retrieve.semantic_floor = 0.0
    eng = HealthRAGEngine(cfg, bundle, HashingEmbedder(256), SynonymMap.load(SYNONYMS), None,
                          OpenRouterClient("sk-or-v1-" + "ab" * 16, transport=httpx.MockTransport(transport)),
                          RuntimeAudit(tmp_path / "a.jsonl"), unsafe_relaxed=True)
    with pytest.raises(ModelUnavailableError):
        eng._chat([{"role": "user", "content": "x"}], "openai/gpt-4o")
    r = eng.ask("What is the dosing schedule in PRT-VX200-P3-001?")
    assert r.outcome in ("error", "validation_failed") and "not permitted" in (r.message + str(r.trace.to_dict()))
    assert not any("gpt-4o" in json.loads(c.content).get("model", "") for c in calls)


def test_sonnet_requests_omit_unsupported_temperature_and_seed():
    from healthrag.llm.openrouter import load_fallback_models

    info = next(m for m in load_fallback_models() if m.id == SONNET)
    assert info.supports_temperature is False and info.supports_seed is False and info.supports_structured_outputs
    seen = {}

    def transport(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"model": SONNET, "choices": [{"message": {"content": "{}"}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0}})

    c = OpenRouterClient("sk-or-v1-" + "cd" * 16, transport=httpx.MockTransport(transport))
    c.chat([{"role": "user", "content": "x"}], SONNET, temperature=0, seed=7, json_mode=True, model_info=info)
    assert "temperature" not in seen and "seed" not in seen and seen["response_format"] == {"type": "json_object"}
