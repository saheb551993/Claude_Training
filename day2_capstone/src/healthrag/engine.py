"""Query engine: redact -> triage -> (retrieve -> generate) -> audit. The UI is a thin view over QueryResult.trace.

Order guarantees (enforced here, tested in tests/):
  * redaction always precedes any external call; the LLM only ever sees redacted text
  * BLOCK / GREETING / CLARIFICATION never reach retrieval or generation
  * the audit record is written BEFORE any answer is returned; if it fails, no answer is shown
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from healthrag.audit import AuditWriteError, RuntimeAudit, sha
from healthrag.config import ALLOWED_MODELS, PIPELINE_VERSION, PipelineConfig
from healthrag.llm.openrouter import ChatResult, LLMError, MissingKeyError, ModelInfo, ModelUnavailableError, OpenRouterClient
from healthrag.prompts.loader import load_templates, prompt_versions
from healthrag.safety.redactor import redact
from healthrag.stages.embed import Embedder
from healthrag.stages.generate import GenerationResult, generate
from healthrag.stages.index import IndexBundle
from healthrag.stages.normalize import SynonymMap
from healthrag.stages.retrieve import Reranker, RetrievalResult, retrieve
from healthrag.trace import PipelineTrace, stage
from healthrag.triage.models import BlockCategory, Route, SubQuery, TriageDecision
from healthrag.triage.react import ToolError, run_react
from healthrag.triage.router import Router


@dataclass
class QueryResult:
    outcome: str  # answered | abstained | blocked | clarification | greeting | error | audit_failed | validation_failed | index_missing | index_stale | missing_key | partial
    route: str
    answer: str = ""  # markdown shown to the user ("" when nothing may be shown)
    message: str = ""  # templated message (refusal / clarification / error)
    citations: list[dict] = field(default_factory=list)
    redaction: dict[str, int] = field(default_factory=dict)
    trace: PipelineTrace = field(default_factory=PipelineTrace)
    latency_ms: dict[str, float] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    badges: list[str] = field(default_factory=list)
    decision: TriageDecision | None = None
    validators: list[dict] = field(default_factory=list)

    @property
    def shown(self) -> str:
        return self.answer or self.message


class HealthRAGEngine:
    def __init__(self, cfg: PipelineConfig, bundle: IndexBundle | None, embedder: Embedder | None, synonyms: SynonymMap | None,
                 reranker: Reranker | None, client: OpenRouterClient | None, audit: RuntimeAudit,
                 model_infos: dict[str, ModelInfo] | None = None, stale_reasons: list[str] | None = None,
                 unsafe_relaxed: bool = False):
        """unsafe_relaxed=True exists ONLY so tests using a weak hashing embedder can lower the abstention threshold / strict flag.
        It cannot be set from the UI; with it False, any config that violates a safety invariant refuses to answer."""
        self.unsafe_relaxed = unsafe_relaxed
        self._served: list[tuple[str, str]] = []
        self.cfg, self.bundle, self.embedder, self.synonyms = cfg, bundle, embedder, synonyms
        self.reranker, self.client, self.audit = reranker, client, audit
        self.model_infos = model_infos or {}
        self.stale_reasons = stale_reasons or []
        self.templates = {k: load_templates(k) for k in ("refusal_templates", "greeting_templates", "disclaimer")}
        self._usage: list[ChatResult] = []

    # ------------------------------------------------------------ LLM adapters (record usage per query)
    def _chat(self, messages: list[dict], model: str, *, json_mode: bool = True, seed: int | None = None) -> ChatResult:
        if not self.client:
            raise MissingKeyError("No OpenRouter client")
        if model not in ALLOWED_MODELS:  # enforced at the call site too: nothing else can ever be called
            raise ModelUnavailableError(f"Model {model!r} is not permitted; allowed: {list(ALLOWED_MODELS)}")
        r = self.client.chat(messages, model, temperature=0.0, max_tokens=self.cfg.generate.max_tokens, seed=seed,
                             json_mode=json_mode, model_info=self.model_infos.get(model))
        self._usage.append(r)
        self._served.append((model, r.model))
        return r

    def _triage_llm(self, messages: list[dict], model: str):
        r = self._chat(messages, model, seed=self.cfg.triage.seed)
        return r.text, {"model": r.model, "prompt": r.prompt_tokens, "completion": r.completion_tokens, "cost": r.cost}

    def _gen_chat(self, messages: list[dict]) -> ChatResult:
        return self._chat(messages, self.cfg.generate.model, seed=self.cfg.generate.seed)

    # ------------------------------------------------------------ main entry
    def ask(self, question: str) -> QueryResult:
        self._usage, self._served = [], []
        trace = PipelineTrace(kind="query", config_hash=self.cfg.hash(), versions={"pipeline": PIPELINE_VERSION})
        badges: list[str] = []
        T = self.templates["refusal_templates"]

        with stage(trace, "redact") as st:
            red = redact(question)
            st.summary = {"entities": red.counts, "total": red.total}
        q = red.text
        trace.query_hash = sha(q)
        problems = [p for p in self.cfg.validate() if not (self.unsafe_relaxed and ("abstain_threshold" in p or "strict_validators" in p))]
        if problems:  # fail closed: a configuration that breaks a safety invariant never answers
            res = QueryResult(outcome="config_invalid", route="", redaction=red.counts, trace=trace,
                              message=T["config_invalid"].format(problems="; ".join(problems)))
            return self._finish(res, q)
        has_key = bool(self.client and self.client.has_key)
        index_ready = self.bundle is not None and not self.stale_reasons
        llm_ok = has_key and self.cfg.triage.use_llm and index_ready  # no point paying for triage when RAG cannot run

        with stage(trace, "triage") as st:
            router = Router(self.cfg.triage, self._triage_llm if llm_ok else None)
            decision = router.route(q)
            st.summary = {"route": decision.route.value, "domain": decision.domain.value if decision.domain else None,
                          "source": decision.source, "llm_calls": decision.llm_calls, "filters": decision.filters.model_dump(exclude_none=True),
                          "missing": decision.missing_identifiers, "block_category": decision.block_category.value if decision.block_category else None}
            if decision.sub_queries:
                st.data["sub_queries"] = [{"text": s.text, "route": s.route.value, "source": s.source} for s in decision.sub_queries]
            if not llm_ok:
                st.degrade("LLM triage unavailable (no key or disabled): rules only")
                badges.append("Triage: rules only" if index_ready else "Triage: rules only (index not ready)")
            if decision.llm_failed:
                st.degrade("LLM triage failed; rule result used")
                badges.append("Triage LLM failed")
        trace.route = decision.route.value

        res = QueryResult(outcome="error", route=decision.route.value, redaction=red.counts, trace=trace, badges=badges, decision=decision)
        try:
            self._dispatch(q, decision, res, T, has_key)
        except MissingKeyError:
            res.outcome, res.message = "missing_key", T["missing_key"]
        except LLMError as exc:
            res.outcome, res.message = "error", f"The model call failed ({type(exc).__name__}). {exc}"
        return self._finish(res, q)

    # ------------------------------------------------------------ dispatch
    def _dispatch(self, q: str, d: TriageDecision, res: QueryResult, T: dict, has_key: bool) -> None:
        if d.route == Route.DIRECT_GREETING:
            G = self.templates["greeting_templates"]
            key = ("navigation" if re.search(r"(?i)how\s+(?:do|can)\s+i|load|build|index|start", q)
                   else "capabilities" if re.search(r"(?i)what\s+(?:can|do)|who\s+are|capabilit", q) else "greeting")
            res.outcome, res.message = "greeting", G[key]
            return
        if d.route == Route.CLINICAL_BOUNDARY_BLOCK:
            cat = (d.block_category or BlockCategory.prompt_injection).value
            res.outcome, res.message = "blocked", T["blocks"][cat]
            return
        if d.route == Route.CLARIFICATION_NEEDED and d.too_large:
            res.outcome, res.message = "clarification", T["input_too_large"]
            return
        if d.route == Route.CLARIFICATION_NEEDED:
            missing = ", ".join(d.missing_identifiers) or "the product code, protocol ID, batch lot or deviation ID"
            tmpl = "clarification_malformed" if d.malformed_identifiers else "clarification"
            res.outcome, res.message = "clarification", T[tmpl].format(missing=missing)
            return
        # ---- RAG route
        if self.bundle is None:
            res.outcome, res.message = "index_missing", T["index_not_built"]
            return
        if self.stale_reasons:
            res.outcome, res.message = "index_stale", T["index_stale"] + " (" + "; ".join(self.stale_reasons) + ")"
            return
        if not has_key:
            res.outcome, res.message = "missing_key", T["missing_key"]
            return
        subs = [s for s in d.sub_queries if s.route == Route.RAG_PROTOCOL_LOOKUP] if d.sub_queries else []
        if len(subs) >= 2:
            self._multi(subs, d, res, T)
        else:
            sq = subs[0] if subs else SubQuery(text=q, route=Route.RAG_PROTOCOL_LOOKUP, domain=d.domain, filters=d.filters)
            self._single(q if not subs else sq.text, sq.domain or d.domain, sq.filters, res, T)
        if d.sub_queries:
            if not res.answer and res.message:  # keep the abstain/validation message visible next to the refusal notes
                res.answer, res.message = res.message, ""
            refused = [s for s in d.sub_queries if s.route == Route.CLINICAL_BOUNDARY_BLOCK]
            for s in refused:
                note = T["blocks"][(s.block_category or BlockCategory.prompt_injection).value]
                res.answer += f"\n\n**Not answered:** \"{s.text}\"\n\n{note}"
            unclear = [s for s in d.sub_queries if s.route == Route.CLARIFICATION_NEEDED]
            for s in unclear:
                res.answer += f"\n\n**Need more information:** \"{s.text}\""
            if (refused or unclear) and res.outcome == "answered":
                res.outcome = "partial"

    def _retrieve(self, q: str, domain, filters, trace: PipelineTrace, name: str = "5_retrieve") -> RetrievalResult:
        with stage(trace, name) as st:
            rr = retrieve(self.bundle, q, filters, domain, self.cfg.retrieve, self.embedder, self.synonyms, self.reranker)
            st.summary = {"mode": rr.mode, "top_dense": None if rr.top_dense is None else round(rr.top_dense, 4),
                          "abstain": rr.abstain, "abstain_reason": rr.abstain_reason, "evidence": [e.chunk_id for e in rr.evidence],
                          "added_synonyms": rr.added_terms[:8], "filters": {k: v for k, v in rr.filters_applied.items() if v}}
            st.data = {"candidates": rr.candidates, "expanded_query": rr.expanded_query,
                       "evidence": [{"chunk_id": e.chunk_id, "dense": e.dense, "bm25": e.bm25, "rrf": e.rrf, "rerank": e.rerank,
                                     "kind": e.kind, "tokens": e.tokens} for e in rr.evidence]}
            for n in rr.notes:
                st.degrade(n) if "relaxed" not in n else st.note(n)
            if rr.mode == "bm25_only":
                st.degrade("Dense retrieval unavailable (BM25-only)")
        return rr

    def _single(self, q: str, domain, filters, res: QueryResult, T: dict) -> None:
        rr = self._retrieve(q, domain, filters, res.trace)
        res.badges += [b for b in ("Dense retrieval unavailable (BM25-only)",) if rr.mode == "bm25_only"]
        if rr.abstain:
            res.outcome = "abstained"
            res.message = T["abstain_no_documents"] if rr.abstain_reason == "no_documents" else T["abstain"]
            return
        self._generate(q, domain, rr, res, T)

    def _generate(self, q: str, domain, rr: RetrievalResult, res: QueryResult, T: dict) -> GenerationResult:
        mi = self.model_infos.get(self.cfg.generate.model)
        if mi and not mi.supports_temperature:
            res.badges.append(f"temperature=0 not enforceable on {self.cfg.generate.model}")
        with stage(res.trace, "6_generate") as st:
            gen = generate(q, rr.evidence, domain, self.cfg.generate, self._gen_chat, self._gen_chat if self.cfg.generate.judge else None)
            st.summary = {"outcome": gen.outcome, "attempts": gen.attempts, "model": self.cfg.generate.model,
                          "validators": {v.id: v.passed for v in gen.report.results}, "injection_flagged": gen.injection_flagged}
            st.data = {"prompts": gen.prompts, "validators": gen.report.as_dicts()}
            if gen.injection_flagged:
                st.degrade(f"prompt-injection text neutralized in {len(gen.injection_flagged)} chunk(s)")
                res.badges.append("Injection-like text neutralized in evidence")
            if gen.outcome in ("validation_failed", "error"):
                st.status = "blocked" if gen.outcome == "validation_failed" else "error"
        res.validators = gen.report.as_dicts()
        cited = {c for s in (gen.output.sections if gen.output else []) for c in s.citations}
        res.citations = [{"chunk_id": e.chunk_id, "doc_id": e.doc_id, "version": e.version, "status": e.status, "section": e.section,
                          "similarity": e.dense, "rerank": e.rerank, "rrf": e.rrf, "cited": e.chunk_id in cited} for e in rr.evidence]
        if gen.outcome == "answered":
            res.outcome, res.answer = "answered", gen.rendered
        elif gen.outcome == "abstained_llm":
            res.outcome, res.answer = "abstained", gen.rendered
        elif gen.outcome == "refused_llm":
            res.outcome, res.answer = "blocked", gen.rendered
        elif gen.outcome == "validation_failed":
            res.outcome, res.message = "validation_failed", T["validation_failed"]
        else:
            res.outcome, res.message = "error", f"The model call failed. {gen.error}"
        return gen

    def _multi(self, subs: list[SubQuery], d: TriageDecision, res: QueryResult, T: dict) -> None:
        by_text = {s.text: s for s in subs}
        retrieved: dict[str, RetrievalResult] = {}

        def tool(text: str) -> RetrievalResult:
            s = by_text[text]
            try:
                return self._retrieve(text, s.domain or d.domain, s.filters, res.trace, f"5_retrieve[{len(retrieved) + 1}]")
            except Exception as exc:  # reportable tool failure feeds the circuit breaker
                raise ToolError(type(exc).__name__) from exc

        with stage(res.trace, "react") as st:
            rr_ctl = run_react([s.text for s in subs], tool, self.cfg.triage)
            st.summary = {"iterations": rr_ctl.iterations, "tripped": rr_ctl.tripped, "unserved": rr_ctl.unserved,
                          "steps": [(s.iteration, s.status, s.args_hash) for s in rr_ctl.steps]}
            if rr_ctl.tripped:
                st.degrade("circuit breaker tripped after repeated identical tool failures")
                res.badges.append("Circuit breaker tripped")
        parts, outcomes = [], []
        for idx, rr in sorted(rr_ctl.results.items()):
            s = subs[idx]
            sub = QueryResult(outcome="error", route=res.route, trace=res.trace)
            if rr.abstain:
                outcomes.append("abstained")
                parts.append(f"**{s.text}**\n\n" + (T["abstain_no_documents"] if rr.abstain_reason == "no_documents" else T["abstain"]))
                continue
            gen = self._generate(s.text, s.domain or d.domain, rr, sub, T)
            outcomes.append(sub.outcome)
            parts.append(f"### {s.text}\n\n" + (sub.answer or sub.message))
            res.citations += sub.citations
            res.validators += sub.validators
            res.badges += [b for b in sub.badges if b not in res.badges]
        for i in rr_ctl.unserved:
            parts.append(f"**{subs[i].text}**\n\nNot answered: the retrieval tool failed repeatedly or the iteration limit was reached.")
        res.answer = "\n\n".join(parts)
        res.outcome = "answered" if outcomes and all(o == "answered" for o in outcomes) and not rr_ctl.unserved else \
            ("partial" if "answered" in outcomes else (outcomes[0] if outcomes else "error"))

    # ------------------------------------------------------------ audit + telemetry (fail closed)
    def _finish(self, res: QueryResult, q: str) -> QueryResult:
        tr = res.trace
        res.latency_ms = tr.timings_ms()
        by_model: dict[str, dict] = {}
        for u in self._usage:
            d = by_model.setdefault(u.model, {"calls": 0, "prompt": 0, "completion": 0, "cost_usd": 0.0})
            d["calls"] += 1
            d["prompt"] += u.prompt_tokens
            d["completion"] += u.completion_tokens
            d["cost_usd"] += u.cost
        swaps = [(a, b) for a, b in self._served if b and not (b == a or b.startswith(a) or a.startswith(b))]
        if swaps:
            res.badges.append(f"Provider served {swaps[0][1]} for requested {swaps[0][0]}")
        res.tokens = {"prompt": sum(u.prompt_tokens for u in self._usage), "completion": sum(u.completion_tokens for u in self._usage)}
        res.cost_usd = round(sum(u.cost for u in self._usage), 8)
        tr.outcome, tr.badges = res.outcome, list(res.badges)
        snap = self.cfg.snapshot()
        record = {
            "query_hash": tr.query_hash, "redaction": res.redaction, "route": res.route, "outcome": res.outcome,
            "domain": res.decision.domain.value if res.decision and res.decision.domain else None,
            "block_category": res.decision.block_category.value if res.decision and res.decision.block_category else None,
            "filters": res.decision.filters.model_dump(exclude_none=True) if res.decision else {},
            "chunk_ids": [c["chunk_id"] for c in res.citations],
            "scores": [{"id": c["chunk_id"], "cos": None if c["similarity"] is None else round(c["similarity"], 4)} for c in res.citations],
            "validators": {v["id"]: v["passed"] for v in res.validators},
            "models": {"triage": self.cfg.triage.model, "generate": self.cfg.generate.model},
            "tokens": res.tokens, "cost_usd": res.cost_usd, "by_model": by_model,
            "latency_ms": res.latency_ms, "total_ms": tr.total_ms(),
            "config_hash": tr.config_hash,
            "config_snapshot": {k: snap[k] for k in ("chunk", "embed", "retrieve", "generate", "triage")},
            "prompts": prompt_versions(),
            "index": ({"hash": self.bundle.meta.index_hash[:16], "corpus": self.bundle.meta.corpus_hash[:16],
                       "embedder": self.bundle.meta.embedder_id, "bm25_only": self.bundle.meta.bm25_only} if self.bundle else None),
            "model_mismatch": [{"requested": a, "served": b} for a, b in swaps], "response_hash": sha(res.shown), "badges": res.badges, "pipeline_version": PIPELINE_VERSION,
        }
        try:
            self.audit.write(record)
        except AuditWriteError:
            res.outcome, res.answer, res.citations = "audit_failed", "", []
            res.message = self.templates["refusal_templates"]["audit_failed"]
        return res
