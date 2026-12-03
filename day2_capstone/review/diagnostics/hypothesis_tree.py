"""Deterministic root-cause diagnostics: stage-walk chain + probe-backed hypothesis trees (no LLM, no network).

1. CHAIN: walk the stages in order and find the FIRST stage whose observed trace diverges from the expectation.
2. TREE: under that stage evaluate candidate causes; every node is a programmatic probe over the trace, config
   and index state. Children are evaluated only when their parent is confirmed (pruning).
Probes never read secrets, raw queries or PHI: they use trace summaries, config values and index metadata.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

STAGE_ORDER = ["redact", "triage", "5_retrieve", "react", "6_generate", "audit"]


@dataclass
class Ctx:
    result: object | None = None  # healthrag.engine.QueryResult
    engine: object | None = None
    client: object | None = None
    error_class: str = ""
    audit_path: object | None = None
    extra: dict = field(default_factory=dict)

    def stage_summary(self, name: str) -> dict:
        st = self.result.trace.get(name) if self.result else None
        return st.summary if st else {}


@dataclass
class Probe:
    confirmed: bool
    detail: str = ""


@dataclass
class Node:
    id: str
    hypothesis: str
    probe: Callable[[Ctx], Probe]
    fix: str = ""
    children: list["Node"] = field(default_factory=list)


@dataclass
class NodeResult:
    id: str
    hypothesis: str
    confirmed: bool
    detail: str
    depth: int
    fix: str = ""
    evaluated: bool = True


@dataclass
class Diagnosis:
    failure_class: str
    first_diverging_stage: str
    nodes: list[NodeResult]

    @property
    def confirmed(self) -> list[NodeResult]:
        return [n for n in self.nodes if n.evaluated and n.confirmed]

    def confirmed_ids(self) -> set[str]:
        return {n.id for n in self.confirmed}


def _evaluate(nodes: list[Node], ctx: Ctx, depth: int, out: list[NodeResult]) -> None:
    for n in nodes:
        try:
            p = n.probe(ctx)
        except Exception as exc:  # a broken probe must never hide the others
            p = Probe(False, f"probe error: {type(exc).__name__}")
        out.append(NodeResult(n.id, n.hypothesis, p.confirmed, p.detail, depth, n.fix))
        if p.confirmed and n.children:
            _evaluate(n.children, ctx, depth + 1, out)
        elif n.children:
            for c in n.children:
                out.append(NodeResult(c.id, c.hypothesis, False, "pruned (parent not confirmed)", depth + 1, c.fix, evaluated=False))


# ----------------------------------------------------------------------------------- probes
def _bundle(ctx):
    return getattr(ctx.engine, "bundle", None)


def p_index_missing(ctx: Ctx) -> Probe:
    b = _bundle(ctx)
    if b is None or b.meta.n_chunks == 0:
        return Probe(True, "no index loaded or zero chunks indexed")
    stale = getattr(ctx.engine, "stale_reasons", [])
    return Probe(bool(stale), "; ".join(stale) if stale else f"{b.meta.n_chunks} chunks indexed, not stale")


def p_filter_narrow(ctx: Ctx) -> Probe:
    s = ctx.stage_summary("5_retrieve")
    if s.get("abstain_reason") == "no_documents":
        return Probe(True, f"filters {s.get('filters')} match no indexed document")
    return Probe(False, f"abstain_reason={s.get('abstain_reason')!r}")


def p_not_normalized(ctx: Ctx) -> Probe:
    b = _bundle(ctx)
    if b is None or b.meta.bm25_only or len(b.vectors) == 0:
        return Probe(False, "no dense vectors")
    err = float(np.max(np.abs(np.linalg.norm(b.vectors[:200], axis=1) - 1.0)))
    return Probe(err > 1e-3, f"max |norm-1| over sampled vectors = {err:.4f}")


def p_embedder_changed(ctx: Ctx) -> Probe:
    b, emb = _bundle(ctx), getattr(ctx.engine, "embedder", None)
    if b is None or emb is None or b.meta.bm25_only:
        return Probe(False, "no embedder/index pair to compare")
    changed = b.meta.embedder_id != emb.model_id
    return Probe(changed, f"index built with {b.meta.embedder_id!r}, query embedder is {emb.model_id!r}")


def p_bm25_only(ctx: Ctx) -> Probe:
    b = _bundle(ctx)
    return Probe(bool(b and b.meta.bm25_only), "index was built in BM25-only (degraded) mode" if b and b.meta.bm25_only else "dense vectors present")


def p_below_threshold(ctx: Ctx) -> Probe:
    s = ctx.stage_summary("5_retrieve")
    thr = ctx.engine.cfg.retrieve.abstain_threshold
    top = s.get("top_dense")
    ok = s.get("abstain_reason") in ("below_threshold", "no_lexical_support") and top is not None
    return Probe(ok, f"top dense cosine {top} vs threshold {thr} (reason {s.get('abstain_reason')})")


def p_threshold_misconfigured(ctx: Ctx) -> Probe:
    thr = ctx.engine.cfg.retrieve.abstain_threshold
    return Probe(thr > 0.60, f"abstain_threshold={thr} (invariant default 0.40; > 0.60 is unusually strict)")


def p_query_unrelated(ctx: Ctx) -> Probe:
    s = ctx.stage_summary("5_retrieve")
    thr = ctx.engine.cfg.retrieve.abstain_threshold
    top = s.get("top_dense")
    return Probe(top is not None and top < thr or s.get("abstain_reason") == "no_lexical_support",
                 f"top cosine {top}; reason {s.get('abstain_reason')} - the query is not supported by the corpus")


def p_http(code_name: str):
    def probe(ctx: Ctx) -> Probe:
        return Probe(ctx.error_class == code_name, f"observed error class: {ctx.error_class or 'none'}")
    return probe


def p_key_missing(ctx: Ctx) -> Probe:
    has = bool(ctx.client and ctx.client.has_key)
    return Probe(not has or ctx.error_class == "MissingKeyError", "no API key set" if not has else "key present")


def p_retries_exhausted(ctx: Ctx) -> Probe:
    log = list(getattr(ctx.client, "retry_log", []) or [])
    mx = ctx.client.net.max_retries if ctx.client else 0
    return Probe(ctx.error_class == "RateLimitError" and len(log) >= mx, f"{len(log)} backoff sleeps {log} (max_retries={mx})")


def p_validator(vid: str):
    def probe(ctx: Ctx) -> Probe:
        failed = [v for v in (ctx.result.validators if ctx.result else []) if v["id"] == vid and not v["passed"]]
        return Probe(bool(failed), failed[0]["detail"] if failed else "validator passed")
    return probe


def p_router_source(source: str):
    def probe(ctx: Ctx) -> Probe:
        s = ctx.stage_summary("triage")
        return Probe(s.get("source") == source, f"triage source={s.get('source')} route={s.get('route')}")
    return probe


def p_missing_identifiers(ctx: Ctx) -> Probe:
    s = ctx.stage_summary("triage")
    return Probe(bool(s.get("missing")), f"missing identifiers: {s.get('missing')}")


def p_audit_unwritable(ctx: Ctx) -> Probe:
    from pathlib import Path

    p = Path(ctx.audit_path)
    parent = p.parent
    if parent.exists() and not parent.is_dir():
        return Probe(True, f"audit directory path {parent.name!r} is a file, not a directory")
    return Probe(not parent.exists() or not __import__("os").access(parent, 2), f"audit directory exists={parent.exists()}")


def p_chain_broken(ctx: Ctx) -> Probe:
    from review.audit_chain import verify_chain

    ok, line, n = verify_chain(Path_(ctx.audit_path))
    return Probe(not ok, f"hash chain {'valid' if ok else f'broken at line {line}'} ({n} entries checked)")


def Path_(p):
    from pathlib import Path

    return Path(p)


# ----------------------------------------------------------------------------------- trees
TREES: dict[str, list[Node]] = {
    "unexpected_abstain": [
        Node("H1", "Index empty, missing or stale", p_index_missing, "Press 'Build / Rebuild Index' in the sidebar."),
        Node("H2", "Metadata/identifier filter too narrow (no document matches)", p_filter_narrow,
             "Check the identifier format and that the document exists in the corpus; relax the filter."),
        Node("H3", "Stored vectors are not L2-normalized", p_not_normalized,
             "Rebuild the index; keep embed.l2_normalize = True."),
        Node("H4", "Query embedder differs from the embedder that built the index", p_embedder_changed,
             "Rebuild the index with the currently selected embedder."),
        Node("H6", "Index is in BM25-only degraded mode", p_bm25_only, "Fix the embedder load failure and rebuild."),
        Node("H5", "Top dense similarity is below the abstention threshold", p_below_threshold,
             "Inspect the query and threshold.", children=[
                 Node("H5a", "Threshold misconfigured (too strict)", p_threshold_misconfigured, "Restore retrieve.abstain_threshold to 0.40."),
                 Node("H5b", "Query genuinely not supported by the corpus", p_query_unrelated, "Abstention is correct; rephrase or add documents."),
             ]),
    ],
    "api_failure": [
        Node("H1", "No API key set", p_key_missing, "Enter the OpenRouter key in the sidebar (never in code)."),
        Node("H2", "Key rejected by OpenRouter (401)", p_http("AuthError"), "Re-enter a valid key; use Test Connection."),
        Node("H3", "Insufficient credits (402)", p_http("CreditsError"), "Top up credits or choose a cheaper model."),
        Node("H4", "Rate limit persisted through all bounded retries (429)", p_retries_exhausted, "Wait and retry; lower request rate or change model."),
        Node("H5", "Request timed out", p_http("LLMTimeoutError"), "Increase network.timeout_s or check connectivity."),
        Node("H6", "Model unavailable or request rejected (400/404)", p_http("ModelUnavailableError"), "Pick another model from the list; no silent swap is done."),
        Node("H7", "Malformed provider response", p_http("LLMProtocolError"), "Retry; if persistent, switch model."),
    ],
    "validation_failure": [
        Node("G1", "Output was not valid JSON for the schema", p_validator("G1"), "Use a model with structured-output support; retry."),
        Node("G2", "Output cited chunk IDs that were not retrieved (hallucinated citation)", p_validator("G2"), "Regenerate; check evidence block formatting."),
        Node("G3", "A section had no citation", p_validator("G3"), "Regenerate; reinforce the citation rule."),
        Node("G4", "A number/dose was not verbatim in the cited source", p_validator("G4"), "Regenerate; do not relax G4."),
        Node("G5", "Advice/diagnosis/verdict phrasing detected", p_validator("G5"), "Regenerate; do not relax G5."),
        Node("G6", "Refusal / insufficient-evidence fields inconsistent", p_validator("G6"), "Regenerate."),
        Node("G9", "PHI-like text in the output", p_validator("G9"), "Block; investigate source chunk."),
    ],
    "route_mismatch": [
        Node("R1", "Decided by deterministic rules", p_router_source("rules"), "Adjust rule patterns in triage/router.py if wrong."),
        Node("R2", "Required identifiers missing or malformed", p_missing_identifiers, "Include the identifier in the question."),
        Node("R3", "Triage LLM failed; fail-safe route used", p_router_source("failsafe"), "Check key/model; fail-safe is CLARIFICATION_NEEDED."),
        Node("R4", "LLM tightened the rule result", p_router_source("rules+llm"), "Review the triage prompt if too aggressive."),
    ],
    "audit_failure": [
        Node("A1", "Audit directory not writable or path is not a directory", p_audit_unwritable, "Fix logs/ permissions; no answer is shown without an audit record."),
        Node("A2", "Audit hash chain is broken (tampering or corruption)", p_chain_broken, "Investigate; archive the log and start a new chain."),
    ],
}


def diagnose(failure_class: str, ctx: Ctx, first_stage: str = "") -> Diagnosis:
    nodes: list[NodeResult] = []
    _evaluate(TREES[failure_class], ctx, 0, nodes)
    return Diagnosis(failure_class, first_stage, nodes)


def first_divergence(expectations: list[tuple[str, bool, str]]) -> str:
    """Chain walk: expectations are (stage, satisfied, note) in pipeline order; returns the first violated stage."""
    for stage_name, ok, _ in sorted(expectations, key=lambda e: STAGE_ORDER.index(e[0]) if e[0] in STAGE_ORDER else 99):
        if not ok:
            return stage_name
    return ""
