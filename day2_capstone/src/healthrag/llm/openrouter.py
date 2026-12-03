"""OpenRouter client (verified against docs on 2026-11-14).

* GET  /api/v1/key              -> {data: {label, usage, limit, limit_remaining, is_free_tier, ...}}
* GET  /api/v1/models           -> public model list (supported_parameters, pricing)
* POST /api/v1/chat/completions -> usage{prompt_tokens, completion_tokens, total_tokens, cost} always included
* Errors: {error: {code, message, metadata}}; 429/503 may carry Retry-After; 402 = credits; 502 = model down.

The API key lives only in this object's private attribute (set from st.session_state by the UI). It is never
logged, never put in an exception message, trace, audit record or repr. Every HTTP call has a timeout; 429/5xx/
timeouts use bounded exponential backoff with jitter. No silent model swaps.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

from healthrag.config import NetworkConfig

BASE_URL = "https://openrouter.ai/api/v1"
FALLBACK_MODELS = Path(__file__).resolve().parents[3] / "data" / "openrouter_models_fallback.json"


class LLMError(Exception):
    """Base class. Messages never contain the key or request bodies."""


class MissingKeyError(LLMError): ...
class AuthError(LLMError): ...
class CreditsError(LLMError): ...
class ModelUnavailableError(LLMError): ...
class RateLimitError(LLMError): ...
class LLMTimeoutError(LLMError): ...
class LLMProtocolError(LLMError): ...


@dataclass
class ModelInfo:
    id: str
    name: str = ""
    context_length: int = 0
    prompt_price: float = 0.0
    completion_price: float = 0.0
    supports_temperature: bool = True
    supports_seed: bool = True
    supports_structured_outputs: bool = False


@dataclass
class ConnectionStatus:
    ok: bool
    label: str = ""
    usage: float | None = None
    limit_remaining: float | None = None
    is_free_tier: bool | None = None
    error: str = ""


@dataclass
class ChatResult:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    latency_ms: float = 0.0
    attempts: int = 1
    finish_reason: str = ""
    cost_estimated: bool = False


def classify_http_error(status: int, body: dict | None) -> LLMError:
    msg = ""
    if isinstance(body, dict):
        err = body.get("error")
        msg = str(err.get("message", "")) if isinstance(err, dict) else ""
    msg = msg[:160]
    if status == 401:
        return AuthError("OpenRouter rejected the API key (401)")
    if status == 402:
        return CreditsError("Insufficient OpenRouter credits (402)")
    if status in (400, 404):
        return ModelUnavailableError(f"Request or model rejected ({status}): {msg}")
    if status == 403:
        return LLMError(f"Forbidden by OpenRouter policy (403): {msg}")
    if status == 429:
        return RateLimitError("Rate limited (429)")
    return LLMError(f"OpenRouter error {status}: {msg}")


class OpenRouterClient:
    def __init__(self, api_key: str | None, net: NetworkConfig | None = None, *,
                 transport: httpx.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep,
                 rng: random.Random | None = None, base_url: str = BASE_URL, referer: str = "", title: str = "Healthcare RAG"):
        raw = (api_key or "").strip()
        self.key_error = "" if (raw.isascii() and raw.isprintable() and not any(c.isspace() for c in raw)) else \
            "The API key contains characters that are not valid in a key (paste only the key itself)"
        self.__key = "" if self.key_error else raw
        self.net = net or NetworkConfig()
        self._sleep = sleep
        self._rng = rng or random.Random(0)
        self.base_url = base_url.rstrip("/")
        self._referer, self._title = referer, title
        self._http = httpx.Client(timeout=self.net.timeout_s, transport=transport)
        self.last_models_error = ""
        self.retry_log: list[float] = []  # sleep durations actually used (for tests/telemetry)

    def __repr__(self) -> str:  # never expose the key
        return f"OpenRouterClient(key_set={bool(self.__key)})"

    def close(self) -> None:
        self._http.close()

    @property
    def has_key(self) -> bool:
        return bool(self.__key)

    def _headers(self) -> dict[str, str]:
        h = {"Authorization": f"Bearer {self.__key}", "Content-Type": "application/json", "X-OpenRouter-Title": self._title}
        if self._referer:
            h["HTTP-Referer"] = self._referer
        return h

    # ---- connection / models
    def test_connection(self) -> ConnectionStatus:
        if self.key_error:
            return ConnectionStatus(False, error=self.key_error)
        if not self.has_key:
            return ConnectionStatus(False, error="No API key entered")
        try:
            r = self._http.get(f"{self.base_url}/key", headers=self._headers(), timeout=self.net.timeout_s)
        except httpx.TimeoutException:
            return ConnectionStatus(False, error="Connection timed out")
        except httpx.HTTPError as exc:
            return ConnectionStatus(False, error=f"Network error ({type(exc).__name__})")
        if r.status_code == 401:
            return ConnectionStatus(False, error="Key rejected (401)")
        if r.status_code != 200:
            return ConnectionStatus(False, error=f"Unexpected status {r.status_code}")
        try:
            d = r.json()["data"]
        except (ValueError, KeyError):
            return ConnectionStatus(False, error="Malformed response from /key")
        return ConnectionStatus(True, label=str(d.get("label", "")), usage=d.get("usage"),
                                limit_remaining=d.get("limit_remaining"), is_free_tier=d.get("is_free_tier"))

    def list_models(self) -> tuple[list[ModelInfo], str]:
        """Returns (models, source) where source is 'live' or 'offline snapshot'."""
        try:
            r = self._http.get(f"{self.base_url}/models", timeout=self.net.timeout_s)
            r.raise_for_status()
            out = []
            for m in r.json()["data"]:
                if ":" in m["id"]:
                    continue
                sp = m.get("supported_parameters") or []
                out.append(ModelInfo(m["id"], m.get("name", ""), int(m.get("context_length") or 0),
                                     float(m["pricing"].get("prompt") or 0), float(m["pricing"].get("completion") or 0),
                                     "temperature" in sp, "seed" in sp, "structured_outputs" in sp or "response_format" in sp))
            if out:
                return sorted(out, key=lambda x: x.id), "live"
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            self.last_models_error = type(exc).__name__  # surfaced by the UI next to the offline-list caption
        return load_fallback_models(), "offline snapshot"

    # ---- chat
    def chat(self, messages: list[dict], model: str, *, temperature: float = 0.0, max_tokens: int = 1200,
             seed: int | None = None, json_mode: bool = False, model_info: ModelInfo | None = None) -> ChatResult:
        if self.key_error:
            raise MissingKeyError(self.key_error)
        if not self.has_key:
            raise MissingKeyError("No OpenRouter API key set")
        body: dict = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if model_info is None or model_info.supports_temperature:
            body["temperature"] = temperature
        if seed is not None and (model_info is None or model_info.supports_seed):
            body["seed"] = seed
        if json_mode and (model_info is None or model_info.supports_structured_outputs):
            body["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        last: LLMError | None = None
        for attempt in range(1, self.net.max_retries + 2):
            try:
                r = self._http.post(f"{self.base_url}/chat/completions", headers=self._headers(), json=body,
                                    timeout=self.net.timeout_s)
            except httpx.TimeoutException:
                last = LLMTimeoutError("Request timed out")
            except httpx.HTTPError as exc:
                last = LLMError(f"Network error ({type(exc).__name__})")
            except (UnicodeError, ValueError) as exc:  # e.g. un-encodable header/body: report, never crash with a traceback
                raise LLMError(f"Request could not be sent ({type(exc).__name__})") from exc
            else:
                if r.status_code == 200:
                    return self._parse(r, model, t0, attempt)
                try:
                    payload = r.json()
                except ValueError:
                    payload = None
                last = classify_http_error(r.status_code, payload)
                if r.status_code not in (408, 429, 500, 502, 503, 504):
                    raise last
                retry_after = _retry_after(r)
                if attempt <= self.net.max_retries:
                    self._backoff(attempt, retry_after)
                    continue
                raise last
            if attempt <= self.net.max_retries:
                self._backoff(attempt, None)
                continue
            raise last
        raise last or LLMError("Unknown failure")

    def _backoff(self, attempt: int, retry_after: float | None) -> None:
        delay = min(self.net.backoff_cap_s, self.net.backoff_base_s * (2 ** (attempt - 1)))
        delay += delay * self.net.backoff_jitter * self._rng.random()
        if retry_after is not None:
            delay = max(delay, min(retry_after, self.net.backoff_cap_s))
        self.retry_log.append(round(delay, 3))
        self._sleep(delay)

    def _parse(self, r: httpx.Response, model: str, t0: float, attempts: int) -> ChatResult:
        try:
            d = r.json()
            choice = d["choices"][0]
            text = choice["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMProtocolError("Malformed chat completion response") from exc
        u = d.get("usage") or {}
        pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        cost = u.get("cost")
        return ChatResult(text=text, model=str(d.get("model", model)), prompt_tokens=pt, completion_tokens=ct,
                          total_tokens=int(u.get("total_tokens") or pt + ct), cost=float(cost or 0.0),
                          latency_ms=(time.perf_counter() - t0) * 1000.0, attempts=attempts,
                          finish_reason=str(choice.get("finish_reason") or ""), cost_estimated=cost is None)


def _retry_after(r: httpx.Response) -> float | None:
    v = r.headers.get("retry-after")
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


def load_fallback_models() -> list[ModelInfo]:
    data = json.loads(FALLBACK_MODELS.read_text(encoding="utf-8"))["models"]
    return [ModelInfo(m["id"], m.get("name", ""), m.get("context_length", 0), m["prompt_price"], m["completion_price"],
                      m["supports_temperature"], m["supports_seed"], m["supports_structured_outputs"]) for m in data]
