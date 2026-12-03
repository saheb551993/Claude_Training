import json

import httpx
import pytest

from healthrag.config import NetworkConfig
from healthrag.llm.openrouter import (AuthError, CreditsError, LLMProtocolError, LLMTimeoutError,
                                      MissingKeyError, ModelUnavailableError, ModelInfo, OpenRouterClient,
                                      RateLimitError, load_fallback_models)

KEY = "sk-or-v1-" + "ab12cd34" * 4  # runtime-assembled test key


def ok_body(text="hi", cost=0.0001):
    return {"model": "m/x", "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16, "cost": cost}}


class Script:
    """Scripted transport: list of httpx.Response or Exception, consumed in order."""

    def __init__(self, *steps):
        self.steps, self.requests = list(steps), []

    def __call__(self, request: httpx.Request):
        self.requests.append(request)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def client(*steps, **net):
    script = Script(*steps)
    sleeps = []
    c = OpenRouterClient(KEY, NetworkConfig(**net), transport=httpx.MockTransport(script), sleep=sleeps.append)
    return c, script, sleeps


def err(status, msg="x", headers=None):
    return httpx.Response(status, json={"error": {"code": status, "message": msg}}, headers=headers or {})


def test_missing_key_makes_no_network_call():
    script = Script()
    c = OpenRouterClient("", transport=httpx.MockTransport(script))
    with pytest.raises(MissingKeyError):
        c.chat([{"role": "user", "content": "x"}], "m/x")
    assert script.requests == [] and not c.test_connection().ok


def test_successful_chat_parses_usage_and_cost():
    c, script, _ = client(httpx.Response(200, json=ok_body("hello", 0.00042)))
    r = c.chat([{"role": "user", "content": "x"}], "m/x", temperature=0, seed=7, json_mode=True)
    assert (r.text, r.prompt_tokens, r.completion_tokens, r.total_tokens, r.cost) == ("hello", 11, 5, 16, 0.00042)
    sent = json.loads(script.requests[0].content)
    assert sent["temperature"] == 0 and sent["seed"] == 7 and sent["response_format"] == {"type": "json_object"}
    assert script.requests[0].headers["authorization"] == f"Bearer {KEY}"


def test_unsupported_parameters_are_not_sent():
    c, script, _ = client(httpx.Response(200, json=ok_body()))
    info = ModelInfo("a/b", supports_temperature=False, supports_seed=False, supports_structured_outputs=False)
    c.chat([{"role": "user", "content": "x"}], "a/b", temperature=0, seed=7, json_mode=True, model_info=info)
    sent = json.loads(script.requests[0].content)
    assert "temperature" not in sent and "seed" not in sent and "response_format" not in sent


def test_429_backs_off_exponentially_then_succeeds():
    c, script, sleeps = client(err(429), err(429), httpx.Response(200, json=ok_body()), backoff_jitter=0.0)
    r = c.chat([{"role": "user", "content": "x"}], "m/x")
    assert r.attempts == 3 and sleeps == [1.0, 2.0]


def test_429_honors_retry_after_and_cap():
    c, _, sleeps = client(err(429, headers={"Retry-After": "5"}), err(429, headers={"Retry-After": "500"}),
                          httpx.Response(200, json=ok_body()), backoff_jitter=0.0)
    c.chat([{"role": "user", "content": "x"}], "m/x")
    assert sleeps == [5.0, 16.0]


def test_429_exhausts_bounded_retries_and_raises_gracefully():
    c, script, sleeps = client(*[err(429)] * 10, max_retries=3, backoff_jitter=0.0)
    with pytest.raises(RateLimitError):
        c.chat([{"role": "user", "content": "x"}], "m/x")
    assert len(script.requests) == 4 and sleeps == [1.0, 2.0, 4.0]


def test_backoff_caps_at_16s():
    c, _, sleeps = client(*[err(503)] * 7, max_retries=6, backoff_jitter=0.0)
    with pytest.raises(Exception):
        c.chat([{"role": "user", "content": "x"}], "m/x")
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 16.0]


@pytest.mark.parametrize("status,exc", [(401, AuthError), (402, CreditsError), (404, ModelUnavailableError)])
def test_non_retryable_errors_fail_fast(status, exc):
    c, script, sleeps = client(err(status), err(status))
    with pytest.raises(exc):
        c.chat([{"role": "user", "content": "x"}], "m/x")
    assert len(script.requests) == 1 and sleeps == []


def test_timeout_is_retried_then_raised():
    c, script, sleeps = client(httpx.ReadTimeout("t"), httpx.ReadTimeout("t"), max_retries=1, backoff_jitter=0.0)
    with pytest.raises(LLMTimeoutError):
        c.chat([{"role": "user", "content": "x"}], "m/x")
    assert len(script.requests) == 2 and sleeps == [1.0]


def test_malformed_json_response_is_a_protocol_error():
    c, _, _ = client(httpx.Response(200, text="<html>not json</html>"))
    with pytest.raises(LLMProtocolError):
        c.chat([{"role": "user", "content": "x"}], "m/x")
    c2, _, _ = client(httpx.Response(200, json={"choices": []}))
    with pytest.raises(LLMProtocolError):
        c2.chat([{"role": "user", "content": "x"}], "m/x")


def test_key_never_leaks_into_repr_errors_or_messages():
    c, _, _ = client(err(401, msg=f"bad {KEY}"))
    assert KEY not in repr(c) and KEY not in str(c.__dict__.get("net"))
    with pytest.raises(AuthError) as e:
        c.chat([{"role": "user", "content": "x"}], "m/x")
    assert KEY not in str(e.value)


def test_test_connection_states():
    good = httpx.Response(200, json={"data": {"label": "sk-or-v1-abc...xyz", "usage": 1.5, "limit_remaining": 8.5,
                                               "is_free_tier": False}})
    c, script, _ = client(good)
    s = c.test_connection()
    assert s.ok and s.usage == 1.5 and s.limit_remaining == 8.5
    assert script.requests[0].url.path.endswith("/api/v1/key")
    assert not client(httpx.Response(401, json={}))[0].test_connection().ok
    assert "malformed" in client(httpx.Response(200, text="oops"))[0].test_connection().error.lower()
    assert "timed out" in client(httpx.ReadTimeout("t"))[0].test_connection().error.lower()


def test_model_list_live_and_offline_fallback():
    live = httpx.Response(200, json={"data": [{"id": "a/b", "name": "AB", "context_length": 1000,
                                               "pricing": {"prompt": "0.1", "completion": "0.2"},
                                               "supported_parameters": ["temperature", "seed", "structured_outputs"]},
                                              {"id": "a/b:free", "pricing": {}, "supported_parameters": []}]})
    models, src = client(live)[0].list_models()
    assert src == "live" and [m.id for m in models] == ["a/b"] and models[0].supports_structured_outputs
    models, src = client(httpx.ConnectError("down"))[0].list_models()
    assert src == "offline snapshot" and any(m.id == "meta-llama/llama-3.2-3b-instruct" for m in models)
    assert all(not m.id.startswith("qwen/qwen-2.5") for m in load_fallback_models())


# ---- independent-review regressions
def test_non_ascii_or_whitespace_keys_are_rejected_cleanly_without_a_crash_or_a_request():
    for bad in ("sk-or-v1-abc…", "sk-or-v1-abc def", "sk-or-v1-abc\nXYZ", "ключ-sk-or-v1-abc"):
        script = Script()
        c = OpenRouterClient(bad, transport=httpx.MockTransport(script))
        st = c.test_connection()
        assert not st.ok and "not valid in a key" in st.error and bad not in st.error
        with pytest.raises(MissingKeyError):
            c.chat([{"role": "user", "content": "x"}], "m/x")
        assert script.requests == [] and not c.has_key
