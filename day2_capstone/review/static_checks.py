"""Named AST / project checks referenced by rules YAML (kind: ast | check)."""
from __future__ import annotations

import ast
import importlib
import re
import sys
from pathlib import Path
from typing import Callable, Iterable

SENSITIVE_NAMES = {"api_key", "openrouter_key", "openrouter_api_key", "raw_query", "query_raw", "secret_key"}
LOG_RECEIVERS = {"logging", "logger", "log", "LOG", "LOGGER"}
LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "log"}
HTTP_METHODS = {"get", "post", "put", "delete", "patch", "request", "stream", "head"}
HTTP_MODULES = {"httpx", "requests"}

AstCheck = Callable[[ast.AST, str], Iterable[tuple[int, str]]]


# ------------------------------------------------------------------ helpers
def _names_in(node: ast.AST) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in SENSITIVE_NAMES:
            out.add(n.value)
    return out


def _is_log_call(call: ast.Call) -> bool:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id == "print"
    if isinstance(f, ast.Attribute) and f.attr in LOG_METHODS and isinstance(f.value, ast.Name):
        return f.value.id in LOG_RECEIVERS
    return False


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}


# ------------------------------------------------------------------ AST checks
def log_secret(tree: ast.AST, _path: str):
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and _is_log_call(n):
            hits = set()
            for a in [*n.args, *[k.value for k in n.keywords]]:
                hits |= _names_in(a) & SENSITIVE_NAMES
            if hits:
                yield n.lineno, f"sensitive value ({', '.join(sorted(hits))}) passed to a log/print call"


def http_timeout(tree: ast.AST, _path: str):
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
            continue
        f = n.func
        recv = f.value.id if isinstance(f.value, ast.Name) else None
        has_timeout = any(k.arg == "timeout" or k.arg is None for k in n.keywords)
        if recv in HTTP_MODULES and f.attr in HTTP_METHODS and not has_timeout:
            yield n.lineno, f"{recv}.{f.attr}() without timeout"
        if recv in HTTP_MODULES and f.attr in {"Client", "AsyncClient", "Session"} and not has_timeout:
            yield n.lineno, f"{recv}.{f.attr}() created without timeout"


def password_input(tree: ast.AST, _path: str):
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "text_input":
            label = ""
            if n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                label = n.args[0].value
            for k in n.keywords:
                if k.arg == "label" and isinstance(k.value, ast.Constant):
                    label = str(k.value.value)
            if "key" not in label.lower():
                continue
            ok = any(
                k.arg == "type" and isinstance(k.value, ast.Constant) and k.value.value == "password"
                for k in n.keywords
            )
            if not ok:
                yield n.lineno, "API-key text_input without type='password'"


def bare_except_pass(tree: ast.AST, _path: str):
    for n in ast.walk(tree):
        if isinstance(n, ast.ExceptHandler):
            body = n.body
            if all(isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)) for s in body):
                yield n.lineno, "exception swallowed silently"


def unclosed_resource(tree: ast.AST, _path: str):
    parents = _parents(tree)

    def enclosing_scope(node: ast.AST) -> ast.AST:
        cur = node
        while cur in parents:
            cur = parents[cur]
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                return cur
        return tree

    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        is_open = isinstance(f, ast.Name) and f.id == "open"
        is_conn = (
            isinstance(f, ast.Attribute)
            and f.attr == "connect"
            and isinstance(f.value, ast.Name)
            and f.value.id == "sqlite3"
        )
        if not (is_open or is_conn):
            continue
        parent = parents.get(n)
        if isinstance(parent, ast.withitem):
            continue
        scope = enclosing_scope(n)
        has_close = any(
            isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "close"
            for c in ast.walk(scope)
        )
        if not has_close:
            yield n.lineno, "resource opened outside a with-block and never closed"


def nonzero_temperature(tree: ast.AST, _path: str):
    for n in ast.walk(tree):
        if isinstance(n, ast.keyword) and n.arg == "temperature":
            v = n.value
            if isinstance(v, ast.Constant) and isinstance(v.value, (int, float)) and v.value != 0:
                yield v.lineno, f"temperature={v.value}"
        if isinstance(n, ast.Dict):
            for k, v in zip(n.keys, n.values):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "temperature"
                    and isinstance(v, ast.Constant)
                    and isinstance(v.value, (int, float))
                    and v.value != 0
                ):
                    yield v.lineno, f"temperature={v.value}"


def unbounded_loop(tree: ast.AST, _path: str):
    for n in ast.walk(tree):
        if isinstance(n, ast.While) and isinstance(n.test, ast.Constant) and n.test.value is True:
            has_exit = any(isinstance(x, (ast.Break, ast.Return)) for b in n.body for x in ast.walk(b))
            if not has_exit:
                yield n.lineno, "while True without break/return"


AST_CHECKS: dict[str, AstCheck] = {
    "log_secret": log_secret,
    "http_timeout": http_timeout,
    "password_input": password_input,
    "bare_except_pass": bare_except_pass,
    "unclosed_resource": unclosed_resource,
    "nonzero_temperature": nonzero_temperature,
    "unbounded_loop": unbounded_loop,
}


# ------------------------------------------------------------------ project checks
def _src_files(root: Path) -> list[Path]:
    src = root / "src"
    return sorted(src.rglob("*.py")) if src.is_dir() else []


def openrouter_backoff(root: Path):
    for p in _src_files(root):
        text = p.read_text(encoding="utf-8", errors="ignore")
        if "openrouter.ai" in text and ("429" not in text or "sleep" not in text):
            yield p.relative_to(root).as_posix(), 1, "OpenRouter client must handle 429 with backoff (sleep)"


def _load_config(root: Path):
    cfg_path = root / "src" / "healthrag" / "config.py"
    if not cfg_path.exists():
        return None
    src_dir = str(root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    for mod in [m for m in sys.modules if m == "healthrag" or m.startswith("healthrag.")]:
        del sys.modules[mod]
    return importlib.import_module("healthrag.config").default_config()


def config_invariants(root: Path):
    try:
        cfg = _load_config(root)
    except Exception as exc:  # report, never crash the audit
        yield "src/healthrag/config.py", 1, f"config failed to load: {type(exc).__name__}"
        return
    if cfg is None:
        return
    rel = "src/healthrag/config.py"
    if not 10.0 <= cfg.chunk.overlap_pct <= 15.0:
        yield rel, 1, f"chunk.overlap_pct={cfg.chunk.overlap_pct} outside 10-15"
    if not cfg.embed.l2_normalize:
        yield rel, 1, "embed.l2_normalize must be True"
    if abs(cfg.retrieve.abstain_threshold - 0.40) > 1e-9:
        yield rel, 1, f"retrieve.abstain_threshold={cfg.retrieve.abstain_threshold} (must default to 0.40)"
    if cfg.generate.temperature != 0 or cfg.triage.temperature != 0:
        yield rel, 1, "temperature must default to 0"
    from healthrag.config import ALLOWED_MODELS

    for label, m in (("triage", cfg.triage.model), ("generate", cfg.generate.model)):
        if m not in ALLOWED_MODELS:
            yield rel, 1, f"{label}.model={m!r} violates the Sonnet-5.5-only policy"


def harness_config(root: Path):
    try:
        cfg = _load_config(root)
    except Exception:
        return
    if cfg is None:
        return
    rel = "src/healthrag/config.py"
    if cfg.triage.max_iterations > 5:
        yield rel, 1, f"triage.max_iterations={cfg.triage.max_iterations} (max 5)"
    if cfg.triage.breaker_threshold != 2:
        yield rel, 1, f"triage.breaker_threshold={cfg.triage.breaker_threshold} (must be 2)"


def required_assets(root: Path):
    prompts = root / "src" / "healthrag" / "prompts"
    stages = root / "src" / "healthrag" / "stages"
    if (stages / "generate.py").exists():
        for name in ("disclaimer.yaml", "refusal_templates.yaml", "greeting_templates.yaml"):
            if not (prompts / name).exists():
                yield f"src/healthrag/prompts/{name}", 1, f"missing required asset {name}"
    if (stages / "normalize.py").exists() and not (root / "data" / "synonyms" / "clinical_synonyms.yaml").exists():
        yield "data/synonyms/clinical_synonyms.yaml", 1, "missing synonym map (index build fails closed)"


def prompt_versions(root: Path):
    prompts = root / "src" / "healthrag" / "prompts"
    if not prompts.is_dir():
        return
    for p in sorted(prompts.glob("*.md")):
        if not re.search(r"\.v\d+\.md$", p.name):
            yield p.relative_to(root).as_posix(), 1, "prompt file lacks .vN version suffix"


def triage_failsafe(root: Path):
    router = root / "src" / "healthrag" / "triage" / "router.py"
    if not router.exists():
        return
    text = router.read_text(encoding="utf-8")
    if not re.search(r"FAILSAFE_ROUTE\s*(?::[^=]+)?=\s*[\w.]*CLARIFICATION_NEEDED", text):
        yield router.relative_to(root).as_posix(), 1, "FAILSAFE_ROUTE must be CLARIFICATION_NEEDED"


def pydantic_v2(root: Path):
    for p in _src_files(root):
        text = p.read_text(encoding="utf-8", errors="ignore")
        for i, line in enumerate(text.splitlines(), start=1):
            if "pydantic.v1" in line:
                yield p.relative_to(root).as_posix(), i, "pydantic.v1 import"


PROJECT_CHECKS = {
    "openrouter_backoff": openrouter_backoff,
    "config_invariants": config_invariants,
    "harness_config": harness_config,
    "required_assets": required_assets,
    "prompt_versions": prompt_versions,
    "triage_failsafe": triage_failsafe,
    "pydantic_v2": pydantic_v2,
}
