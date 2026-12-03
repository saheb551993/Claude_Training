"""Healthcare RAG assistant - Streamlit UI.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import statistics
import time

import numpy as np
import pandas as pd
import streamlit as st

from rag.chunking import TokenCounter, build_chunks
from rag.config import (CRITERIA_WEIGHTS, DEFAULT_MODEL, KPI_TARGETS, PARAM_GROUPS,
                        RECOMMENDATIONS, Params, index_signature, total_score)
from rag.evaluate import run_ablation
from rag.index import HybridIndex, embed_chunks
from rag.llm import (GenResult, build_messages, check_openrouter_key, explain_error,
                     make_client, stream_answer)
from rag.loaders import load_file

st.set_page_config(page_title="Healthcare RAG Assistant", page_icon="🩺", layout="wide")

EMBED_CHOICES = ["BAAI/bge-base-en-v1.5", "BAAI/bge-small-en-v1.5", "BAAI/bge-large-en-v1.5"]
RERANK_CHOICES = ["Xenova/ms-marco-MiniLM-L-6-v2", "Xenova/ms-marco-MiniLM-L-12-v2",
                  "BAAI/bge-reranker-base"]


# ------------------------------------------------------------------ cached heavy resources
@st.cache_resource(show_spinner="Loading embedding model (first run downloads it)...")
def get_embedder(name: str):
    from fastembed import TextEmbedding
    return TextEmbedding(name)


@st.cache_resource(show_spinner="Loading reranker (first run downloads it)...")
def get_reranker(name: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(name)


# ------------------------------------------------------------------------------ state
def init_state() -> None:
    ss = st.session_state
    ss.setdefault("api_key", "")
    ss.setdefault("index", None)
    ss.setdefault("built_params", None)
    ss.setdefault("corpus_stats", None)
    ss.setdefault("file_rows", [])
    ss.setdefault("file_cache", {})
    ss.setdefault("messages", [])
    ss.setdefault("qlog", [])
    ss.setdefault("ablation", None)
    ss.setdefault("counter", None)


init_state()
ss = st.session_state


# --------------------------------------------------------------------------- sidebar
def sidebar_params() -> Params:
    d = Params()
    with st.expander("Hyper-parameters (defaults = Recommendation #1)", expanded=False):
        st.caption("Chunking / embedding / HNSW build changes need a rebuild.")
        st.markdown("**Chunking**")
        child = st.number_input("Child chunk tokens", 64, 480, d.child_tokens, 16)
        overlap = st.number_input("Child overlap tokens", 0, 200, d.child_overlap, 5)
        parent = st.number_input("Parent window tokens", 256, 4096, d.parent_tokens, 128)
        mins = st.number_input("Merge sections below (tokens)", 0, 300, d.min_section_tokens, 10)
        st.markdown("**Embedding / HNSW**")
        emb = st.selectbox("Embedding model", EMBED_CHOICES, 0)
        m = st.number_input("HNSW M", 8, 64, d.hnsw_m, 4)
        efc = st.number_input("HNSW efConstruction", 40, 500, d.hnsw_ef_construction, 20)
        efs = st.number_input("HNSW efSearch", 16, 512, d.hnsw_ef_search, 16)
        st.markdown("**Retrieval**")
        kd = st.number_input("Dense candidates", 5, 100, d.k_dense, 5)
        kb = st.number_input("BM25 candidates", 5, 100, d.k_bm25, 5)
        rrf = st.number_input("RRF k", 1, 200, d.rrf_k, 5)
        wd = st.slider("RRF weight - dense", 0.0, 2.0, d.w_dense, 0.1)
        wb = st.slider("RRF weight - BM25", 0.0, 2.0, d.w_bm25, 0.1)
        use_rr = st.checkbox("Cross-encoder rerank", d.use_rerank)
        rr_model = st.selectbox("Reranker", RERANK_CHOICES, 0)
        rr_n = st.number_input("Candidates to rerank", 5, 60, d.rerank_candidates, 5)
        topk = st.number_input("Final top-k", 1, 15, d.top_k, 1)
        ctx = st.number_input("Max context tokens", 1000, 40000, d.max_context_tokens, 500)
        st.markdown("**Generation**")
        model = st.text_input("OpenRouter model id", DEFAULT_MODEL)
        maxt = st.number_input("max_tokens", 256, 64000, d.max_tokens, 256)
        hist = st.number_input("Chat turns kept", 0, 10, d.history_turns, 1)
    return Params(child_tokens=child, child_overlap=overlap, parent_tokens=parent,
                  min_section_tokens=mins, embed_model=emb, hnsw_m=m, hnsw_ef_construction=efc,
                  hnsw_ef_search=efs, k_dense=kd, k_bm25=kb, rrf_k=rrf, w_dense=wd, w_bm25=wb,
                  use_rerank=use_rr, rerank_model=rr_model, rerank_candidates=rr_n, top_k=topk,
                  max_context_tokens=ctx, model=model.strip() or DEFAULT_MODEL, max_tokens=maxt,
                  history_turns=hist)


with st.sidebar:
    st.title("🩺 Healthcare RAG")
    st.subheader("1 · OpenRouter key")
    ss.api_key = st.text_input("API key", ss.api_key, type="password", placeholder="sk-or-v1-...",
                               help="Kept in this browser session only; never written to disk.")
    if st.button("Validate key", disabled=not ss.api_key):
        ok, msg = check_openrouter_key(ss.api_key)
        (st.success if ok else st.error)(msg)

    st.subheader("2 · Upload documents")
    uploads = st.file_uploader("PDF or Word (.docx)", type=["pdf", "docx"],
                               accept_multiple_files=True)
    params = sidebar_params()
    build_clicked = st.button("Build / rebuild index", type="primary", disabled=not uploads,
                              width="stretch")

    st.divider()
    st.warning("**PHI notice.** Embeddings and the index stay local, but the retrieved passages "
               "and your question are sent to OpenRouter and the model provider. Only upload "
               "de-identified data unless your agreement (BAA) covers it.", icon="⚠️")
    if st.button("Clear chat"):
        ss.messages, ss.qlog = [], []
        st.rerun()


# --------------------------------------------------------------------- index building
def build_index(files, p: Params) -> None:
    embedder = get_embedder(p.embed_model)
    reranker = get_reranker(p.rerank_model) if p.use_rerank else None
    counter = TokenCounter(getattr(getattr(embedder, "model", None), "tokenizer", None))
    chunk_sig = (p.child_tokens, p.child_overlap, p.parent_tokens, p.min_section_tokens,
                 p.embed_model)

    all_chunks, all_parents, vec_parts, rows = [], {}, [], []
    parse_s = embed_s = 0.0
    with st.status("Building index...", expanded=True) as status:
        for f in files:
            data = f.getvalue()
            h = hashlib.sha256(data).hexdigest()
            key = (h, chunk_sig)
            if key not in ss.file_cache:
                st.write(f"Parsing & chunking **{f.name}**")
                t0 = time.perf_counter()
                try:
                    parsed = load_file(f.name, data)
                    chunks, parents = build_chunks(parsed, h[:8], counter, p)
                except Exception as e:  # noqa: BLE001
                    st.error(f"{f.name}: {e}")
                    rows.append({"file": f.name, "pages": None, "chunks": 0, "status": f"error: {e}"})
                    continue
                parse_s_f = time.perf_counter() - t0
                if not chunks:
                    rows.append({"file": f.name, "pages": parsed.n_pages, "chunks": 0,
                                 "status": "; ".join(parsed.warnings) or "no text extracted"})
                    continue
                st.write(f"Embedding {len(chunks)} chunks with `{p.embed_model}`")
                t0 = time.perf_counter()
                vecs = embed_chunks(embedder, chunks, p.embed_batch)
                ss.file_cache[key] = {"parsed": parsed, "chunks": chunks, "parents": parents,
                                      "vecs": vecs, "parse_s": parse_s_f,
                                      "embed_s": time.perf_counter() - t0}
            e = ss.file_cache[key]
            parse_s += e["parse_s"]
            embed_s += e["embed_s"]
            all_chunks += e["chunks"]
            all_parents.update(e["parents"])
            vec_parts.append(e["vecs"])
            rows.append({"file": f.name, "pages": e["parsed"].n_pages or "n/a (docx)",
                         "chars": e["parsed"].n_chars, "chunks": len(e["chunks"]),
                         "status": "; ".join(e["parsed"].warnings) or "ok"})
        ss.file_rows = rows
        if not all_chunks:
            status.update(label="No indexable text found.", state="error")
            return
        st.write("Building HNSW + BM25 indexes")
        idx = HybridIndex(embedder, reranker, all_chunks, all_parents, np.vstack(vec_parts), p)
        toks = [c.tokens for c in all_chunks]
        ss.index, ss.counter, ss.built_params = idx, counter, p
        ss.corpus_stats = {
            "files": len([r for r in rows if r.get("chunks")]),
            "pages": sum(r["pages"] for r in rows if isinstance(r.get("pages"), int)),
            "chunks": len(all_chunks), "parents": len(all_parents),
            "tok_mean": statistics.mean(toks), "tok_median": statistics.median(toks),
            "tok_p95": float(np.percentile(toks, 95)), "tok_max": max(toks),
            "over_limit_pct": 100 * sum(t > 512 for t in toks) / len(toks),
            "parse_s": parse_s, "embed_s": embed_s, "hnsw_s": idx.hnsw_build_s,
            "bm25_s": idx.bm25_build_s, "dim": idx.dim, "vec_mb": idx.vec_bytes / 1e6,
        }
        ss.ablation = None
        status.update(label=f"Index ready: {len(all_chunks)} chunks", state="complete")


if build_clicked:
    build_index(uploads, params)

stale = ss.built_params is not None and index_signature(ss.built_params) != index_signature(params)

# -------------------------------------------------------------------------------- tabs
tab_chat, tab_arch, tab_kpi = st.tabs(["💬 Chat", "🏗️ RAG architecture & recommendations",
                                       "📊 Hyper-parameters & KPIs"])


def kpi_frame(k: dict) -> pd.DataFrame:
    rows = [("Dense search (ms)", k["dense"]), ("BM25 search (ms)", k["bm25"]),
            ("RRF fusion (ms)", k["fusion"]), ("Rerank (ms)", k["rerank"]),
            ("Retrieval total (ms)", k["retrieval_ms"]),
            ("Context tokens -> LLM", k["ctx_tokens"]), ("Sources used", k["n_sources"]),
            ("Top rerank score", k["top_rerank"]),
            ("Time to first token (ms)", k["ttft_ms"]), ("LLM total (ms)", k["llm_ms"]),
            ("Input tokens", k["in_tok"]), ("Output tokens", k["out_tok"]),
            ("Est. cost (USD)", k["cost"]), ("Stop reason", k["stop"])]
    return pd.DataFrame({"KPI": [r[0] for r in rows],
                         "value": [("-" if r[1] is None else
                                    (f"{r[1]:.4f}" if r[0].startswith("Est.") else
                                     f"{r[1]:.1f}" if isinstance(r[1], float) else str(r[1])))
                                   for r in rows]})


def show_extras(m: dict) -> None:
    if m.get("sources"):
        with st.expander(f"Sources ({len(m['sources'])})"):
            for s in m["sources"]:
                score = f" · rerank {s['rerank']:.2f}" if s.get("rerank") is not None else ""
                st.markdown(f"**[{s['id']}] {s['doc']}** — {s['section']} {s['pages']}{score}")
                st.caption(s["text"][:1200] + ("…" if len(s["text"]) > 1200 else ""))
    if m.get("kpis"):
        with st.expander("Query KPIs"):
            st.dataframe(kpi_frame(m["kpis"]), hide_index=True, width="stretch")


with tab_chat:
    st.caption("Answers come only from your uploaded documents, with [S#] citations. "
               "Not a substitute for clinical judgement.")
    if ss.index is None:
        st.info("Upload PDF / Word files in the sidebar, then press **Build / rebuild index**.")
    if stale:
        st.warning("Chunking / embedding / HNSW settings changed - rebuild the index to apply them.")
    for m in ss.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            show_extras(m)

    if question := st.chat_input("Ask about your documents...",
                                 disabled=ss.index is None or not ss.api_key):
        with st.chat_message("user"):
            st.markdown(question)
        prior = [m for m in ss.messages]
        # Short follow-ups ("and for children?") are expanded with the previous question.
        last_q = next((m["content"] for m in reversed(prior) if m["role"] == "user"), "")
        query = f"{last_q} {question}" if last_q and len(question.split()) < 6 else question

        # Retrieval uses the *built* parameters for index-time fields, live ones for the rest.
        qp = params
        res = ss.index.search(query, qp)
        ctx, sources, ctx_tokens = ss.index.build_context(res.hits, ss.counter, qp.max_context_tokens)
        kp = {"dense": res.timings_ms["dense"], "bm25": res.timings_ms["bm25"],
              "fusion": res.timings_ms["fusion"], "rerank": res.timings_ms["rerank"],
              "retrieval_ms": res.timings_ms["total"], "ctx_tokens": ctx_tokens,
              "n_sources": len(sources),
              "top_rerank": next((h.rerank for h in res.hits if h.rerank is not None), None),
              "ttft_ms": None, "llm_ms": None, "in_tok": None, "out_tok": None, "cost": None,
              "stop": None}
        gen = GenResult()
        with st.chat_message("assistant"):
            if not sources:
                answer = "I couldn't find anything relevant in the uploaded documents."
                st.markdown(answer)
            else:
                try:
                    client = make_client(ss.api_key)
                    msgs = build_messages(prior, question, ctx, qp.history_turns)
                    answer = st.write_stream(
                        stream_answer(client, qp.model, qp.max_tokens, msgs, gen))
                    if gen.stop_reason == "refusal":
                        st.warning("The model declined to answer this request (safety refusal).")
                    elif gen.stop_reason == "max_tokens":
                        st.warning("Answer was cut off at max_tokens - raise it in the sidebar.")
                except Exception as e:  # noqa: BLE001
                    answer = ""
                    st.error(explain_error(e))
            kp.update(ttft_ms=gen.ttft_ms, llm_ms=gen.total_ms, in_tok=gen.input_tokens,
                      out_tok=gen.output_tokens, cost=gen.cost_usd, stop=gen.stop_reason)
            msg = {"role": "assistant", "content": answer or "_(no answer - see error above)_",
                   "sources": sources, "kpis": kp}
            show_extras(msg)
        if answer:  # keep failed turns out of the model-visible history
            ss.messages += [{"role": "user", "content": question}, msg]
            ss.qlog.append(kp)

# ----------------------------------------------------------------- architecture tab
with tab_arch:
    st.subheader("Three recommendations for a PDF-heavy healthcare assistant")
    st.caption("Scores (0-10 per criterion, weighted to 100) are engineering judgement, not "
               "benchmark results. Weights: " +
               ", ".join(f"{k} {int(v * 100)}%" for k, v in CRITERIA_WEIGHTS.items()))
    recs = sorted(RECOMMENDATIONS, key=lambda r: -total_score(r["scores"]))
    df = pd.DataFrame([{"Recommendation": r["name"], "Score /100": total_score(r["scores"]),
                        **dict(zip(CRITERIA_WEIGHTS, r["scores"]))} for r in recs])
    st.dataframe(df, hide_index=True, width="stretch")
    st.bar_chart(pd.DataFrame({"Score /100": [total_score(r["scores"]) for r in recs]},
                              index=[r["name"].split(" - ")[0] for r in recs]))
    comp = pd.DataFrame({
        "": ["Chunking", "Tokenization", "Embedding", "Indexing", "Vector DB", "Why"],
        **{r["name"].split(" - ")[0] + (" (IMPLEMENTED)" if i == 0 else ""):
           [r["chunking"], r["tokenization"], r["embedding"], r["indexing"], r["vector_db"],
            r["why"]] for i, r in enumerate(recs)}})
    st.dataframe(comp, hide_index=True, width="stretch")

    st.subheader("Running pipeline (Recommendation #1)")
    st.graphviz_chart("""
    digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontsize=11];
      up [label="PDF / DOCX upload"]; parse [label="Parse\\nstrip headers/footers\\nkeep tables"];
      chunk [label="Structure-aware\\nparent/child chunking"]; emb [label="BGE-base embeddings\\n(local ONNX)"];
      hnsw [label="FAISS HNSW"]; bm [label="BM25"]; q [label="Question", fillcolor="#fdf2e0"];
      rrf [label="RRF fusion"]; rr [label="Cross-encoder\\nrerank"]; par [label="Expand to\\nparent section"];
      llm [label="Claude Sonnet 5.5\\nvia OpenRouter", fillcolor="#e3f4e6"]; ans [label="Cited answer [S#]", fillcolor="#e3f4e6"];
      up -> parse -> chunk -> emb -> hnsw; chunk -> bm; q -> hnsw; q -> bm; hnsw -> rrf; bm -> rrf;
      rrf -> rr -> par -> llm -> ans; }
    """)

# ----------------------------------------------------------------------------- KPI tab
with tab_kpi:
    st.subheader("Hyper-parameters in effect")
    built = ss.built_params.as_dict() if ss.built_params else {}
    rows = []
    for group, items in PARAM_GROUPS.items():
        for key, label in items:
            rows.append({"group": group, "parameter": label, "value": str(getattr(params, key)),
                         "index built with": str(built.get(key, "-"))})
    rows.append({"group": "Generation", "parameter": "temperature / top_p",
                 "value": "model default (Sonnet 5.5 rejects overrides)", "index built with": "-"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Corpus & index KPIs (measured)")
    cs = ss.corpus_stats
    if not cs:
        st.info("Build an index to see corpus KPIs.")
    else:
        c = st.columns(5)
        c[0].metric("Files", cs["files"]); c[1].metric("Pages", cs["pages"])
        c[2].metric("Child chunks", cs["chunks"]); c[3].metric("Parent sections", cs["parents"])
        c[4].metric("Embedding dim", cs["dim"])
        c = st.columns(5)
        c[0].metric("Chunk tokens mean", f"{cs['tok_mean']:.0f}")
        c[1].metric("median / p95", f"{cs['tok_median']:.0f} / {cs['tok_p95']:.0f}")
        c[2].metric("max", cs["tok_max"])
        c[3].metric("Over 512-tok limit", f"{cs['over_limit_pct']:.1f}%")
        c[4].metric("Vectors in RAM", f"{cs['vec_mb']:.1f} MB")
        c = st.columns(4)
        c[0].metric("Parse+chunk (s)", f"{cs['parse_s']:.2f}")
        c[1].metric("Embedding (s)", f"{cs['embed_s']:.2f}")
        c[2].metric("HNSW build (s)", f"{cs['hnsw_s']:.2f}")
        c[3].metric("BM25 build (s)", f"{cs['bm25_s']:.2f}")
        st.dataframe(pd.DataFrame(ss.file_rows), hide_index=True, width="stretch")

        st.markdown("**Retrieval ablation (offline proxy)**")
        st.caption("Queries are sentences taken from your own chunks, so numbers are optimistic. "
                   "Use them to compare modes and sanity-check the index, not as accuracy claims.")
        n_q = st.slider("Synthetic queries", 10, 100, 30, 10)
        if st.button("Run ablation") and ss.index is not None:
            with st.spinner("Running..."):
                ss.ablation = run_ablation(ss.index, ss.built_params, n_q)
        if ss.ablation:
            st.dataframe(pd.DataFrame(ss.ablation), hide_index=True, width="stretch")
        elif ss.ablation == []:
            st.info("Not enough sentence-length text to build queries.")

    st.subheader("Live query KPIs (this session)")
    ql = ss.qlog
    if not ql:
        st.info("Ask a question in the Chat tab.")
    else:
        def avg(key):
            vals = [q[key] for q in ql if q[key] is not None]
            return statistics.mean(vals) if vals else None

        c = st.columns(5)
        c[0].metric("Questions", len(ql))
        r = avg("retrieval_ms"); c[1].metric("Avg retrieval (ms)", "-" if r is None else f"{r:.0f}")
        t = avg("ttft_ms"); c[2].metric("Avg TTFT (ms)", "-" if t is None else f"{t:.0f}")
        l = avg("llm_ms"); c[3].metric("Avg LLM total (ms)", "-" if l is None else f"{l:.0f}")
        c[4].metric("Session cost (USD)", f"{sum(q['cost'] or 0 for q in ql):.4f}")
        st.dataframe(pd.DataFrame(ql)[["retrieval_ms", "rerank", "ctx_tokens", "n_sources",
                                       "top_rerank", "ttft_ms", "llm_ms", "in_tok", "out_tok",
                                       "cost", "stop"]], width="stretch")

    st.subheader("Target KPIs for clinical validation")
    st.caption("Targets to verify with a labelled question set reviewed by clinicians. "
               "These are goals, not measured results.")
    st.dataframe(pd.DataFrame(KPI_TARGETS, columns=["KPI", "target"]), hide_index=True,
                 width="stretch")
