"""Step 5 - Indexing: build a knowledge graph (docs, chunks, entities)."""
import json
import re

import networkx as nx
import numpy as np
from networkx.readwrite import node_link_data

ENTITY_PATTERNS = [
    (re.compile(r"\bSections?\s+(\d+[A-Z]{0,3})(?:\(\d+\))?", re.I), lambda m: f"Section {m.group(1).upper()}"),
    (re.compile(r"\bGSTR-?\s?(\d+[A-Z]?)\b"), lambda m: f"GSTR-{m.group(1)}"),
    (re.compile(r"\bForms?\s+(\d{1,2}[A-Z]{1,4}|\d{2}[A-Z]{1,2}|16A?)\b"), lambda m: f"Form {m.group(1).upper()}"),
    (re.compile(r"\bITR-?\s?(\d)\b"), lambda m: f"ITR-{m.group(1)}"),
    (re.compile(r"\b(TDS|ITC|IRN|IRP|GSTIN|PAN|AIS|QRMP|TNMM|CGST)\b"), lambda m: m.group(1)),
    (re.compile(r"\b(Advance [Tt]ax|Transfer [Pp]ricing|E-invoicing)\b"), lambda m: m.group(1).title()),
]


def extract_entities(text: str) -> set[str]:
    out = set()
    for pat, fmt in ENTITY_PATTERNS:
        for m in pat.finditer(text):
            out.add(fmt(m))
    return out


def build_graph(docs, chunks, embeddings: np.ndarray, sim_threshold: float) -> nx.Graph:
    g = nx.Graph()
    for d in docs:
        g.add_node(f"doc:{d['source']}", type="Document", label=d["source"])
    seen_sources = set()
    for c in chunks:
        cid = f"chunk:{c['id']}"
        g.add_node(cid, type="Chunk", label=c["id"], section=c["section"])
        doc = f"doc:{c['source']}"
        if doc not in g:
            g.add_node(doc, type="Document", label=c["source"])
        g.add_edge(doc, cid, type="HAS_CHUNK")
        for e in extract_entities(c["text"]):
            eid = f"ent:{e}"
            if eid not in g:
                g.add_node(eid, type="Entity", label=e)
            g.add_edge(cid, eid, type="MENTIONS")
    for a, b in zip(chunks, chunks[1:]):
        if a["source"] == b["source"]:
            g.add_edge(f"chunk:{a['id']}", f"chunk:{b['id']}", type="NEXT")
    if len(chunks) > 1:
        sims = embeddings @ embeddings.T
        iu = np.triu_indices(len(chunks), k=1)
        for i, j in zip(*iu):
            if sims[i, j] >= sim_threshold and not g.has_edge(f"chunk:{chunks[i]['id']}", f"chunk:{chunks[j]['id']}"):
                g.add_edge(f"chunk:{chunks[i]['id']}", f"chunk:{chunks[j]['id']}", type="SIMILAR", weight=float(sims[i, j]))
    return g


def save_graph(g: nx.Graph, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(node_link_data(g, edges="edges")))


def graph_kpis(g: nx.Graph) -> dict:
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
            "density": nx.density(g) if g.number_of_nodes() > 1 else 0.0,
            "components": nx.number_connected_components(g) if g.number_of_nodes() else 0}
