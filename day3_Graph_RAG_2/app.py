"""Streamlit UI: PwC India Tax Compliance Graph RAG (Steps 1-6)."""
import streamlit as st

from config import UPLOAD_DIR, Hyperparams
from pipeline import COND, EDGES, NODES, compute_skip, edge_locked, run_pipeline, sample_files
from rag import answer, load_graph
from steps.loader import SUPPORTED
from viz import EDGE_COLORS, NODE_COLORS, edge_key, sphere_figure, sphere_figure_2d, workflow_figure

st.set_page_config(page_title="Tax Compliance Graph RAG", layout="wide")
st.title("PwC India - Tax Compliance Graph RAG")
st.caption("Steps 1-6: Data format > Chunking > Tokenization > Embedding > Indexing > Vector DB (LangGraph). "
           "Illustrative corpus - not legal advice.")

ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("chat", [])
ss.setdefault("result", None)
ss.setdefault("highlight", set())

t_chat, t_sphere, t_flow, t_kpi = st.tabs(["1. Upload & Chat", "2. Sphere Graph", "3. Workflow", "4. Hyperparameters & KPIs"])


def hp_now() -> Hyperparams:
    return Hyperparams(chunk_size=ss.get("hp_cs", 256), chunk_overlap=ss.get("hp_co", 40),
                       top_k=ss.get("hp_k", 5), similarity_threshold=ss.get("hp_st", 0.60))


# ---- Tab 4 is evaluated first so widget values exist for the other tabs ----
with t_kpi:
    st.subheader("Hyperparameters (applied on the next pipeline run)")
    c = st.columns(4)
    c[0].slider("chunk_size (tokens)", 64, 480, 256, 16, key="hp_cs")
    c[1].slider("chunk_overlap (tokens)", 0, 120, 40, 5, key="hp_co")
    c[2].slider("top_k (retrieval)", 1, 10, 5, key="hp_k")
    c[3].slider("similarity_threshold (graph edges)", 0.3, 0.95, 0.60, 0.05, key="hp_st")
    st.subheader("KPIs (last run)")
    r = ss.result
    if r:
        k = r["kpis"]
        m = st.columns(4)
        m[0].metric("Chunks / avg tokens", f"{k['chunks']} / {k['avg_tokens']}")
        m[1].metric("Pipeline latency", f"{k['latency_s']} s")
        m[2].metric("Graph nodes / edges", f"{k['graph_nodes']} / {k['graph_edges']}",
                    f"density {k['density']}, {k['components']} component(s)", delta_color="off")
        m[3].metric(f"Hit-rate@{r['hp']['top_k']}", f"{k['hit_rate']:.0%}")
        st.caption("Hit-rate = share of the built-in eval questions (data/eval_qa.json) whose expected source file is in the top-k.")
        st.dataframe([{**h["hp"], **h["kpis"]} for h in ss.history], width="stretch")
    else:
        st.info("Run the pipeline in tab 1 to see KPIs.")

# ---- Tab 3: workflow ----
with t_flow:
    st.subheader("LangGraph workflow (generated from the compiled pipeline definition)")
    apply_run = st.checkbox("Apply my selection to the next run (unticking an optional step, or an edge touching it, skips that step)", key="apply_skip")
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Nodes**")
        node_on = {}
        for name, step, label, optional in NODES:
            locked = not optional and apply_run
            v = st.checkbox(f"Step {step}: {label}" + ("" if optional else " (required)"), True, key=f"n_{name}", disabled=locked)
            node_on[name] = True if locked else v
        st.markdown("**Edges**")
        edge_on = {}
        for e in EDGES:
            locked = edge_locked(e) and apply_run
            v = st.checkbox(f"{e[0]} -> {e[1]}" + (" (conditional)" if e in COND else "") + (" (locked)" if locked else ""),
                            True, key=f"e_{e[0]}_{e[1]}", disabled=locked)
            edge_on[e] = True if locked else v
    with right:
        st.plotly_chart(workflow_figure(NODES, EDGES, node_on, edge_on, COND), width="stretch")
        st.caption("Solid = normal edge, dashed = conditional edge (red = early exit to END on empty/invalid input). Greyed = deselected. "
                   "With 'Apply' on: edges touching Tokenization/Indexing bypass that step; the required chain and error exits are locked.")
        skipped = compute_skip(node_on, edge_on) if apply_run else []
        st.info("Next run will skip: " + (", ".join(skipped) if skipped else "nothing"))
        if ss.result:
            st.write("Last run trace:", " > ".join(ss.result["trace"]))
skip = compute_skip(node_on, edge_on) if apply_run else []

# ---- Tab 1: upload + chat ----
with t_chat:
    up = st.file_uploader("Upload tax documents (PDF, TXT, MD, CSV, JSON)", accept_multiple_files=True,
                          type=[e.lstrip(".") for e in SUPPORTED])
    use_sample = st.checkbox("Include the built-in sample corpus", True)
    if st.button("Run pipeline (Steps 1-6)", type="primary"):
        files = (sample_files() if use_sample else []) + [(f.name, f.getvalue()) for f in up or []]
        hp = hp_now()
        with st.spinner("Running LangGraph pipeline (first run loads the embedding model)..."):
            res = run_pipeline(files, hp, skip)
        if res.get("error"):
            st.error(f"Pipeline stopped: {res['error']}")
        else:
            ss.result = res
            ss.history.append({"hp": res["hp"], "kpis": res["kpis"]})
            ss.chat, ss.highlight = [], set()
            ss.flash = f"Indexed {res['kpis']['chunks']} chunks in {res['kpis']['latency_s']}s. Trace: " + " > ".join(res["trace"])
            st.rerun()  # re-render so tabs 2-4 (drawn earlier) pick up the new result
    if ss.get("flash"):
        st.success(ss.flash)
    st.divider()
    for role, text in ss.chat:
        st.chat_message(role).markdown(text)
    q = st.chat_input("Ask about GST, TDS, income-tax or transfer-pricing compliance...")
    if q:
        if not ss.result:
            st.warning("Run the pipeline first.")
        else:
            with st.spinner("Retrieving and answering..."):
                out = answer(q, ss.result["hp"]["top_k"])
            ss.chat += [("user", q), ("assistant", out["answer"] + f"\n\n_mode: {out['mode']}_")]
            ss.highlight = {f"chunk:{h['id']}" for h in out["hits"]}
            st.rerun()

# ---- Tab 2: sphere ----
with t_sphere:
    g = load_graph() if ss.result else None
    if not g or g.number_of_nodes() == 0:
        st.info("Run the pipeline (with Indexing enabled) to see the graph.")
    else:
        c1, c2 = st.columns([1, 3])
        with c1:
            nt = st.multiselect("Node types", list(NODE_COLORS), list(NODE_COLORS))
            et = st.multiselect("Edge types", list(EDGE_COLORS), list(EDGE_COLORS))
            avail = sorted((n for n in g if g.nodes[n]["type"] in nt), key=lambda n: g.nodes[n]["label"])
            sel = st.multiselect("Individual nodes (remove to hide)", avail, avail, format_func=lambda n: g.nodes[n]["label"])
            elabel = lambda k: " - ".join(sorted(g.nodes[n]["label"] for n in k))
            cand = {}
            for u, v, d in g.edges(data=True):
                if d["type"] in et and u in sel and v in sel:
                    cand[edge_key(u, v)] = f"{elabel(edge_key(u, v))} [{d['type']}]"
            keys = sorted(cand, key=lambda k: cand[k])
            sel_e = st.multiselect("Individual edges (remove to hide)", keys, keys, format_func=lambda k: cand[k])
            mode = st.radio("Render mode", ["Compatible (no WebGL)", "3D (needs WebGL)"],
                            help="Use Compatible if you see 'WebGL is not supported'.")
            if mode.startswith("Compatible"):
                az = st.slider("Rotate (azimuth)", 0, 360, 30, key="az")
                el = st.slider("Tilt (elevation)", -90, 90, 20, key="el")
            st.caption("Black-outlined nodes were retrieved for your last chat answer.")
        with c2:
            if mode.startswith("Compatible"):
                fig = sphere_figure_2d(g, nt, et, set(sel), ss.highlight, az, el, set(sel_e))
            else:
                fig = sphere_figure(g, nt, et, set(sel), ss.highlight, set(sel_e))
            st.plotly_chart(fig, width="stretch")
