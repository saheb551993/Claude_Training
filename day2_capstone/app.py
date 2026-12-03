"""Healthcare RAG & Multi-Agent app (Streamlit). A thin view over healthrag.* - no pipeline logic lives here.

The OpenRouter key exists ONLY in st.session_state (typed into a password input). It is never written to disk,
logs, traces or the audit trail.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from healthrag.audit import RuntimeAudit  # noqa: E402
from healthrag.config import ALLOWED_MODELS, PipelineConfig, default_config  # noqa: E402
from healthrag.engine import HealthRAGEngine  # noqa: E402
from healthrag.llm.openrouter import OpenRouterClient, load_fallback_models  # noqa: E402
from healthrag.pipeline import build_offline  # noqa: E402
from healthrag.stages.embed import load_embedder  # noqa: E402
from healthrag.stages.index import load_index, stale_reasons  # noqa: E402
from healthrag.stages.normalize import SynonymMap, corpus_hash, verify_manifest  # noqa: E402
from healthrag.stages.retrieve import CrossEncoderReranker  # noqa: E402
from review.audit_chain import verify_chain  # noqa: E402

CORPUS = ROOT / "data" / "corpus" / "synthetic"
SYNONYMS = ROOT / "data" / "synonyms" / "clinical_synonyms.yaml"
import os  # noqa: E402

INDEX_DIR = Path(os.environ.get("HEALTHRAG_INDEX_DIR") or ROOT / "data" / "index")
DEV_AUDIT = ROOT / "logs" / "claude_dev_audit.jsonl"
RUNTIME_AUDIT = Path(os.environ.get("HEALTHRAG_RUNTIME_AUDIT") or ROOT / "logs" / "runtime_audit.jsonl")

st.set_page_config(page_title="Healthcare RAG", page_icon="🩺", layout="wide")


# ----------------------------------------------------------------------------- session state
def ss_init() -> None:
    d = st.session_state
    d.setdefault("api_key", "")  # lives ONLY here
    d.setdefault("cfg", default_config())
    d.setdefault("conn", None)
    d.setdefault("models", None)
    d.setdefault("models_source", "")
    d.setdefault("bundle", None)
    d.setdefault("embedder", None)
    d.setdefault("reranker", None)
    d.setdefault("build_trace", None)
    d.setdefault("corpus_loaded", False)
    d.setdefault("chat", [])
    d.setdefault("suite", None)
    d.setdefault("audit_result", None)


ss_init()
cfg: PipelineConfig = st.session_state.cfg


def client() -> OpenRouterClient:
    return OpenRouterClient(st.session_state.api_key, cfg.network)


def model_infos() -> dict:
    return {m.id: m for m in (st.session_state.models or load_fallback_models())}


def current_stale() -> list[str]:
    b = st.session_state.bundle
    if b is None:
        return []
    try:
        syn = SynonymMap.load(SYNONYMS)
        emb = st.session_state.embedder
        return stale_reasons(b.meta, cfg, corpus_hash(CORPUS), syn.sha256, emb.model_id if emb else None)
    except Exception as exc:
        return [f"could not verify index freshness ({type(exc).__name__})"]


def try_load_existing_index() -> None:
    if st.session_state.bundle is None and (INDEX_DIR / "meta.json").exists():
        try:
            st.session_state.bundle = load_index(INDEX_DIR, cfg)
            st.session_state.corpus_loaded = True
        except Exception as exc:
            st.session_state.bundle = None
            st.sidebar.warning(f"Existing index could not be loaded ({type(exc).__name__}); rebuild it.")


def ensure_models():
    if st.session_state.embedder is None and st.session_state.bundle is not None and not st.session_state.bundle.meta.bm25_only:
        try:
            st.session_state.embedder = load_embedder(cfg.embed)
        except Exception:
            st.session_state.embedder = None
    if cfg.retrieve.rerank and st.session_state.reranker is None:
        try:
            st.session_state.reranker = CrossEncoderReranker(cfg.retrieve.rerank_model)
        except Exception:
            st.session_state.reranker = None


def make_engine() -> HealthRAGEngine:
    ensure_models()
    return HealthRAGEngine(cfg, st.session_state.bundle, st.session_state.embedder, SynonymMap.load(SYNONYMS),
                           st.session_state.reranker, client(), RuntimeAudit(RUNTIME_AUDIT), model_infos(), current_stale())


try_load_existing_index()

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("Control Center")
    st.subheader("OpenRouter")
    st.session_state.api_key = st.text_input("OpenRouter API Key", type="password", value=st.session_state.api_key,
                                             placeholder="sk-or-v1-...", help="Kept only in this browser session's memory.")
    c1, c2 = st.columns([1, 1])
    if c1.button("Test connection", use_container_width=True):
        cl = client()
        st.session_state.conn = cl.test_connection()
        models, src = cl.list_models()
        st.session_state.models, st.session_state.models_source = models, src
        cl.close()
    conn = st.session_state.conn
    if conn is None:
        c2.markdown(":gray-badge[not tested]")
    elif conn.ok:
        c2.markdown(":green-badge[connected]")
        st.caption(f"Key label: {conn.label or 'n/a'} | usage: {conn.usage} | remaining: {conn.limit_remaining}")
    else:
        c2.markdown(":red-badge[failed]")
        st.caption(conn.error)

    all_models = st.session_state.models or load_fallback_models()
    models = [m for m in all_models if m.id in ALLOWED_MODELS] or [m for m in load_fallback_models() if m.id in ALLOWED_MODELS]
    ids = [m.id for m in models]
    if st.session_state.models_source:
        st.caption(f"Model list: {st.session_state.models_source}")
    st.caption("Model policy: Claude Sonnet 5.5 is the only permitted LLM (triage and generation).")
    for label, attr in (("Triage model", "triage"), ("Synthesis generator model", "generate")):
        sect = getattr(cfg, attr)
        sect.model = st.selectbox(label, ids, index=ids.index(sect.model) if sect.model in ids else 0, key=f"model_{attr}")
    gm = next((m for m in all_models if m.id == cfg.generate.model), None)
    if gm and not gm.supports_temperature:
        st.warning("Sonnet 5.5 on OpenRouter does not accept `temperature` or `seed`, so temperature=0 cannot be enforced. "
                   "Routing, retrieval, validators and the audit trail stay deterministic; the model's wording may vary between runs.")

    st.divider()
    st.subheader("Corpus & index")
    problems = verify_manifest(CORPUS)
    if st.button("Load synthetic corpus", use_container_width=True):
        st.session_state.corpus_loaded = not problems
    if problems:
        st.error("Corpus integrity check failed: " + "; ".join(problems[:3]))
    elif st.session_state.corpus_loaded:
        st.caption(f"Corpus loaded and manifest verified ({len(list(CORPUS.rglob('*.md')))} documents, SYNTHETIC).")
    if st.button("Build / Rebuild Index", type="primary", use_container_width=True, disabled=not st.session_state.corpus_loaded):
        with st.spinner("Building index (stages 1-4)..."):
            try:
                st.session_state.embedder = None
                bundle, trace = build_offline(cfg, CORPUS, SYNONYMS, INDEX_DIR, embedder="auto")
                st.session_state.bundle, st.session_state.build_trace = bundle, trace
                try:
                    st.session_state.embedder = None if bundle.meta.bm25_only else load_embedder(cfg.embed)
                except Exception:
                    st.session_state.embedder = None
            except Exception as exc:
                st.error(f"Build failed: {type(exc).__name__}: {exc}")
    b = st.session_state.bundle
    stale = current_stale()
    if b is None:
        st.markdown(":gray-badge[index not built]")
    elif stale:
        st.markdown(":orange-badge[index stale]")
        st.caption("; ".join(stale))
    else:
        st.markdown(":green-badge[index built]")
        st.caption(f"{b.meta.n_chunks} chunks | {b.meta.embedder_id} | dim {b.meta.dim} | {b.meta.backend}")
        if b.meta.bm25_only:
            st.warning("Dense retrieval unavailable (BM25-only)")

    st.divider()
    st.subheader("Pipeline stages")
    with st.expander("1 · Normalization"):
        cfg.normalize.nfkc = st.checkbox("NFKC normalization", cfg.normalize.nfkc)
        cfg.normalize.collapse_whitespace = st.checkbox("Collapse whitespace", cfg.normalize.collapse_whitespace)
    with st.expander("2 · Chunking"):
        cfg.chunk.size_tokens = st.slider("Chunk size (tokens)", 100, 450, cfg.chunk.size_tokens, 10)
        cfg.chunk.overlap_pct = st.slider("Overlap % (invariant 10-15)", 10.0, 15.0, cfg.chunk.overlap_pct, 0.5)
        cfg.chunk.tables_atomic = st.checkbox("Keep tables atomic", cfg.chunk.tables_atomic, disabled=True, help="Locked: table integrity invariant")
    with st.expander("3 · Embedding"):
        cfg.embed.model_name = st.text_input("Embedding model", cfg.embed.model_name)
        st.checkbox("L2-normalize vectors", True, disabled=True, help="Locked invariant")
        cfg.embed.bm25_k1 = st.slider("BM25 k1", 0.5, 2.5, cfg.embed.bm25_k1, 0.1)
        cfg.embed.bm25_b = st.slider("BM25 b", 0.0, 1.0, cfg.embed.bm25_b, 0.05)
    with st.expander("4 · Index"):
        cfg.index.backend = st.selectbox("Vector store", ["chroma", "faiss"], index=["chroma", "faiss"].index(cfg.index.backend))
    with st.expander("5 · Retrieval & rerank"):
        cfg.retrieve.top_k_dense = st.slider("Dense top-k", 5, 50, cfg.retrieve.top_k_dense)
        cfg.retrieve.top_k_bm25 = st.slider("BM25 top-k", 5, 50, cfg.retrieve.top_k_bm25)
        cfg.retrieve.rrf_k = st.slider("RRF k", 10, 100, cfg.retrieve.rrf_k)
        cfg.retrieve.abstain_threshold = st.slider("Abstain threshold (dense cosine, minimum 0.40)", 0.40, 0.95, max(0.40, cfg.retrieve.abstain_threshold), 0.01,
                                                   help="Mandated invariant: the app abstains below 0.40; it can only be made stricter")
        cfg.retrieve.rerank = st.checkbox("Cross-encoder rerank (off by default: measured to hurt table chunks)", cfg.retrieve.rerank)
        cfg.retrieve.rerank_top_n = st.slider("Final evidence chunks", 1, 10, cfg.retrieve.rerank_top_n)
        cfg.retrieve.context_token_budget = st.slider("Context budget (tokens)", 500, 6000, cfg.retrieve.context_token_budget, 100)
    with st.expander("6 · Generation & validation"):
        cfg.generate.max_tokens = st.slider("Max output tokens", 200, 3000, cfg.generate.max_tokens, 100)
        cfg.generate.regenerate_once = st.checkbox("Regenerate once on validation failure", cfg.generate.regenerate_once)
        st.checkbox("Strict numeric validation (every number in every rendered field)", True, disabled=True, help="Locked invariant")
        cfg.generate.strict_validators = True
        cfg.generate.judge = st.checkbox("LLM faithfulness judge (advisory, extra call)", cfg.generate.judge)
        st.caption("Temperature is fixed at 0.")
    with st.expander("Triage"):
        cfg.triage.use_llm = st.checkbox("Use LLM to tighten routing (rules always run first)", cfg.triage.use_llm)
        st.caption(f"ReAct bounds: max_iterations={cfg.triage.max_iterations}, circuit breaker after {cfg.triage.breaker_threshold} duplicate failures.")
    probs = cfg.validate()
    if probs:
        st.error("; ".join(probs))

tab1, tab2, tab3, tab4 = st.tabs(["Triage & Grounded Chat", "6-Stage X-Ray", "Code-Review & Debug", "Governance Audit Log"])

BADGE = {"RAG_PROTOCOL_LOOKUP": ":blue-badge[RAG_PROTOCOL_LOOKUP]", "DIRECT_GREETING": ":gray-badge[DIRECT_GREETING]",
         "CLARIFICATION_NEEDED": ":orange-badge[CLARIFICATION_NEEDED]", "CLINICAL_BOUNDARY_BLOCK": ":red-badge[CLINICAL_BOUNDARY_BLOCK]"}


def render_result(res, show_latency=True) -> None:
    d = res.decision
    cols = st.columns([3, 3, 2])
    cols[0].markdown("**Route** " + BADGE.get(res.route, res.route) + (f" · domain `{d.domain.value}`" if d and d.domain else ""))
    if res.redaction:
        cols[1].markdown(f"**PHI redaction** :orange-badge[{sum(res.redaction.values())} redacted: {', '.join(sorted(res.redaction))}]")
    else:
        cols[1].markdown("**PHI redaction** :green-badge[none detected]")
    cols[2].markdown(f"**Outcome** `{res.outcome}`")
    for b in res.badges:
        st.markdown(f":orange-badge[{b}]")
    if res.answer:
        st.markdown(res.answer)
    elif res.message:
        {"blocked": st.error, "greeting": st.info}.get(res.outcome, st.warning)(res.message)
    if res.citations:
        st.markdown("**Sources**")
        st.dataframe([{"Doc / SOP ID": c["doc_id"], "Version": c["version"], "Status": c["status"], "Section": c["section"],
                       "Similarity": None if c["similarity"] is None else round(c["similarity"], 3),
                       "Rerank": None if c["rerank"] is None else round(c["rerank"], 2), "Cited in answer": c["cited"], "Chunk": c["chunk_id"]}
                      for c in res.citations], use_container_width=True, hide_index=True)
    if show_latency and res.latency_ms:
        st.markdown("**Latency (ms)** " + " · ".join(f"{k} **{v}**" for k, v in res.latency_ms.items()) + f" · total **{sum(res.latency_ms.values()):.0f}**")
    if res.tokens.get("prompt") or res.tokens.get("completion"):
        st.caption(f"Tokens: {res.tokens.get('prompt', 0)} in / {res.tokens.get('completion', 0)} out · cost ${res.cost_usd:.6f}")
    if res.validators:
        with st.expander("Validators (G1-G10)"):
            st.dataframe([{"ID": v["id"], "Check": v["name"], "Passed": v["passed"], "Detail": v["detail"]} for v in res.validators],
                         use_container_width=True, hide_index=True)


# ----------------------------------------------------------------------------- tab 1
with tab1:
    st.subheader("Triage & Grounded Chat")
    st.caption("Informational synthesis of SYNTHETIC protocols, SOPs, batch records and guidelines. No diagnosis, treatment advice, "
               "causality judgment or regulatory determination.")
    if not st.session_state.api_key:
        st.info("Enter your OpenRouter API key in the sidebar to enable model calls. Greetings, boundary blocks and clarifications work without it.")
    for turn in st.session_state.chat:
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            render_result(turn["res"])
    q = st.chat_input("Ask about a protocol, SOP, batch record, medical-information response or guideline...")
    if q:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            with st.spinner("Working..."):
                res = make_engine().ask(q)
            render_result(res)
        st.session_state.chat.append({"q": q, "res": res})
    if st.session_state.chat and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()

# ----------------------------------------------------------------------------- tab 2
with tab2:
    st.subheader("6-Stage Pipeline X-Ray")
    bt = st.session_state.build_trace
    if bt is None:
        st.info("Load the corpus and press 'Build / Rebuild Index' to see stages 1-4. (Stages 5-6 appear after you ask a question.)")
    else:
        s1, s2, s3, s4 = (bt.get(n) for n in ("1_normalize", "2_chunk", "3_embed", "4_index"))
        st.markdown(f"**Config hash** `{bt.config_hash[:12]}` · versions {bt.versions}")
        for badge in bt.badges:
            st.warning(badge)
        with st.expander("Stage 1 · Normalized corpus text", expanded=True):
            st.json(s1.summary)
            docs = s1.data["documents"]
            pick = st.selectbox("Document", [d["doc_key"] for d in docs], key="xr_doc")
            d = next(x for x in docs if x["doc_key"] == pick)
            st.code(d["preview"], language="markdown")
            st.caption(f"Status {d['status']} · {d['chars']} chars · synonym terms added to its search text: {d['synonym_terms_added'] or 'none'}")
        with st.expander("Stage 2 · Chunk boundaries", expanded=True):
            st.json(s2.summary)
            ch = [c for c in s2.data["chunks"] if c["chunk_id"].startswith(pick.split("@")[0] + "@v" + pick.split("@v")[1])] or s2.data["chunks"][:30]
            st.dataframe([{"Chunk": c["chunk_id"], "Kind": c["kind"], "Section": c["section"], "Tokens": c["tokens"],
                           "Chars": f"{c['char_start']}-{c['char_end']}", "Overlap(prev)": c["overlap_prev_tokens"], "Parent": c["parent_id"],
                           "Table": c["table_id"]} for c in ch], use_container_width=True, hide_index=True)
            st.caption("Tables, lists and criteria are atomic; oversize tables become row-group chunks sharing a table ID.")
        with st.expander("Stage 3 · Token counts & vector dimensions", expanded=True):
            st.json(s3.summary)
            st.dataframe([{"Chunk": t["chunk_id"], "Chunk tokens": t["chunk_tokens"], "Search-text tokens": t["search_text_tokens"],
                           "Embedder tokens": t["embedder_tokens"], "BM25 terms": t["bm25_terms"]} for t in s3.data["token_counts"][:60]],
                         use_container_width=True, hide_index=True)
        with st.expander("Stage 4 · Final vector DB payload", expanded=True):
            st.json(s4.summary)
            st.json(s4.data["payload"][:5] or {"note": "no vector payload (BM25-only index or FAISS backend)"})
            st.json(s4.data["meta"])
    last = next((t["res"] for t in reversed(st.session_state.chat) if t["res"].trace.get("5_retrieve")), None)
    st.markdown("---")
    if last is None:
        st.info("Stages 5-6 appear here after a question that reaches retrieval.")
    else:
        r5, r6 = last.trace.get("5_retrieve"), last.trace.get("6_generate")
        with st.expander("Stage 5 · Index search candidates", expanded=True):
            st.json(r5.summary)
            cand = r5.data["candidates"]
            c = st.columns(3)
            c[0].markdown("**Dense (cosine)**")
            c[0].dataframe(cand.get("dense", []), hide_index=True)
            c[1].markdown("**BM25**")
            c[1].dataframe(cand.get("bm25", []), hide_index=True)
            c[2].markdown("**RRF fused**")
            c[2].dataframe(cand.get("fused", []), hide_index=True)
            st.caption("Expanded query: " + r5.data.get("expanded_query", ""))
            st.dataframe(r5.data["evidence"], hide_index=True)
        if r6:
            with st.expander("Stage 6 · Generation & validators", expanded=True):
                st.json(r6.summary)
                st.dataframe(r6.data.get("validators", []), hide_index=True)
                st.caption(f"Prompts: {r6.data.get('prompts')}")

# ----------------------------------------------------------------------------- tab 3
with tab3:
    st.subheader("Code-Review & Automated Debug Console")
    st.caption("Runs the same rules engine the Claude hooks use, then injects synthetic faults (no network, no real key).")
    if st.button("Run Code-Review Agent Audit", type="primary"):
        from review.failure_suite import run_suite
        from review.rules_engine import blocking, load_rules, scan_project

        with st.spinner("Scanning project files against .claude/skills rules..."):
            rs = load_rules(ROOT)
            findings = scan_project(ROOT, rs)
        with st.spinner("Running synthetic clinical / API failure suite..."):
            try:
                suite = run_suite(CORPUS, SYNONYMS)
            except Exception as exc:
                suite = None
                st.error(f"Failure suite could not run: {type(exc).__name__}: {exc}")
        st.session_state.audit_result = {"rules": rs, "findings": findings, "suite": suite, "blocking": blocking(findings)}
    ar = st.session_state.audit_result
    if ar:
        f, suite = ar["findings"], ar["suite"]
        a, b_, c_ = st.columns(3)
        a.metric("Rules loaded", len(ar["rules"].rules))
        b_.metric("Static findings (critical/high)", len(ar["blocking"]))
        c_.metric("Failure cases passed", f"{suite.passed}/{len(suite.cases)}" if suite else "n/a")
        st.markdown("#### Static & compliance audit")
        if f:
            st.dataframe([x.as_dict() for x in f], use_container_width=True, hide_index=True)
        else:
            st.success("PASS - no findings against the skills' rules.")
        st.markdown("#### Synthetic failure suite")
        if suite:
            st.dataframe([{"ID": c.id, "Case": c.name, "Fault injected": c.fault, "Result": "PASS" if c.passed else "FAIL",
                           "First diverging stage": c.first_divergence or "-", "Injected cause": c.injected_cause or "-",
                           "Diagnosis confirmed": c.diagnosis_ok} for c in suite.cases], use_container_width=True, hide_index=True)
            for c in suite.cases:
                with st.expander(f"{'✅' if c.passed else '❌'} {c.id} · {c.name}"):
                    st.markdown("**Expectations (pipeline order)**")
                    st.dataframe(c.expectations, hide_index=True, use_container_width=True)
                    if c.diagnosis:
                        st.markdown(f"**Root-cause tree `{c.diagnosis.failure_class}`** (probes over trace/config/index - no LLM)")
                        for n in c.diagnosis.nodes:
                            mark = "🟢 CONFIRMED" if (n.evaluated and n.confirmed) else ("⚪ pruned" if not n.evaluated else "⚫ ruled out")
                            st.markdown(f"{'&nbsp;' * 6 * n.depth}**{n.id}** {mark} - {n.hypothesis}  \n{'&nbsp;' * 6 * n.depth}<small>{n.detail}" +
                                        (f" → *{n.fix}*" if n.confirmed and n.fix else "") + "</small>", unsafe_allow_html=True)
                    st.json(c.observed)
    else:
        st.info("Press the button to run the audit and the failure suite.")

# ----------------------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Claude Hooks & Governance Audit Log")
    top = st.columns([1, 1, 2])
    if top[0].button("Refresh"):
        st.rerun()
    ok, broken, n = verify_chain(DEV_AUDIT)
    top[1].markdown(f"**Dev audit hash chain** " + (f":green-badge[valid · {n} entries]" if ok else f":red-badge[BROKEN at line {broken}]"))
    st.markdown("#### `logs/claude_dev_audit.jsonl` (written by Claude Code hooks)")
    rows = []
    if DEV_AUDIT.exists():
        for line in DEV_AUDIT.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if rows:
        ev = sorted({r.get("event", "?") for r in rows})
        pick = st.multiselect("Filter by event", ev, default=ev)
        st.dataframe([{k: v for k, v in r.items() if k not in ("prev_hash",)} for r in reversed(rows) if r.get("event") in pick][:500],
                     use_container_width=True, hide_index=True)
    else:
        st.info("No dev audit entries yet. Hook activity appears here once Claude Code edits files in this project.")
    st.markdown("#### Runtime audit & OpenRouter telemetry")
    ra = RuntimeAudit(RUNTIME_AUDIT)
    rok, rbroken, rn = ra.verify()
    st.markdown("**Runtime hash chain** " + (f":green-badge[valid · {rn} entries]" if rok else f":red-badge[BROKEN at line {rbroken}]"))
    t = ra.telemetry()
    m = st.columns(4)
    m[0].metric("Queries", t["queries"])
    m[1].metric("Prompt tokens", t["prompt_tokens"])
    m[2].metric("Completion tokens", t["completion_tokens"])
    m[3].metric("Cost (USD)", f"${t['cost_usd']:.5f}")
    if t["by_model"]:
        st.dataframe([{"Model": k, **v} for k, v in t["by_model"].items()], hide_index=True, use_container_width=True)
    qrows = ra.read(200)
    if qrows:
        st.dataframe([{"ts": r.get("ts"), "route": r.get("route"), "outcome": r.get("outcome"), "redactions": sum((r.get("redaction") or {}).values()),
                       "chunks": len(r.get("chunk_ids") or []), "prompt": (r.get("tokens") or {}).get("prompt"),
                       "completion": (r.get("tokens") or {}).get("completion"), "cost_usd": r.get("cost_usd"), "total_ms": r.get("total_ms"),
                       "validators_failed": [k for k, v in (r.get("validators") or {}).items() if not v], "query_hash": r.get("query_hash")}
                      for r in reversed(qrows)], use_container_width=True, hide_index=True)
        st.caption("Records hold hashes, counts, IDs and versions only - never raw queries, answers, PHI or API keys.")
