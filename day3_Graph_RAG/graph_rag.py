"""GraphRAG: LLM triple extraction -> NetworkX graph -> LangGraph QA pipeline (OpenRouter)."""
import json, os, re, threading
from pathlib import Path
from typing import TypedDict
import networkx as nx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()
BASE = Path(__file__).parent
GRAPH_PATH = BASE / "data" / "graph.json"
DOCS = BASE / "data" / "docs"
UPLOADS = BASE / "data" / "uploads"
lock = threading.Lock()

llm = ChatOpenAI(
    model=os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-5.5"),
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
)

G = nx.MultiDiGraph()
chunks: dict[str, str] = {}


def _json(text: str):
    m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    return json.loads(m.group(1)) if m else None


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def save():
    GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
    GRAPH_PATH.write_text(json.dumps({"graph": nx.node_link_data(G, edges="edges"), "chunks": chunks}))


def load():
    global G
    if GRAPH_PATH.exists():
        d = json.loads(GRAPH_PATH.read_text())
        G = nx.node_link_graph(d["graph"], edges="edges", multigraph=True, directed=True)
        chunks.update(d["chunks"])


def split(text: str, size=1200):
    paras, cur, out = [p for p in text.split("\n") if p.strip()], "", []
    for p in paras:
        if len(cur) + len(p) > size and cur:
            out.append(cur); cur = ""
        cur += p + "\n"
    if cur.strip():
        out.append(cur)
    return out


EXTRACT = """Extract a knowledge graph from the text. Return ONLY JSON:
{"triples":[{"head":"","head_type":"","relation":"","tail":"","tail_type":""}]}
Use canonical full entity names, short UPPER_SNAKE relation names, types like Person/Company/Organization/Product/Location/Project/Concept.
Text:
"""


def index_text(name: str, text: str) -> dict:
    n_tr = 0
    with lock:
        for i, ch in enumerate(split(text)):
            cid = f"{name}#{i}"
            if cid in chunks:
                continue
            chunks[cid] = ch
            try:
                data = _json(llm.invoke(EXTRACT + ch).content) or {}
            except Exception as e:
                print("extract error", e); continue
            for t in data.get("triples", []):
                h, ta = t.get("head"), t.get("tail")
                if not h or not ta:
                    continue
                for nm, ty in ((h, t.get("head_type")), (ta, t.get("tail_type"))):
                    k = norm(nm)
                    if k not in G:
                        G.add_node(k, label=nm.strip(), type=ty or "Entity", chunks=[cid])
                    elif cid not in G.nodes[k]["chunks"]:
                        G.nodes[k]["chunks"].append(cid)
                G.add_edge(norm(h), norm(ta), relation=t.get("relation", "RELATED_TO"), chunk=cid)
                n_tr += 1
        save()
    return {"triples": n_tr, "nodes": G.number_of_nodes(), "edges": G.number_of_edges()}


# ---------- LangGraph query pipeline ----------
class State(TypedDict, total=False):
    question: str
    entities: list[str]
    nodes: list[str]
    triples: list[str]
    sources: list[str]
    answer: str


def extract_entities(s: State):
    r = llm.invoke('List the named entities in this question as a JSON array of strings only.\nQuestion: ' + s["question"])
    try:
        ents = _json(r.content) or []
    except Exception:
        ents = []
    return {"entities": [str(e) for e in ents]}


def retrieve_subgraph(s: State):
    seeds = set()
    for e in s["entities"]:
        k = norm(e)
        for n in G.nodes:
            if k == n or (len(k) > 2 and (k in n or n in k)):
                seeds.add(n)
    nodes = set(seeds)
    und = G.to_undirected(as_view=True)
    for n in seeds:
        nodes |= set(nx.single_source_shortest_path_length(und, n, cutoff=2))
    triples, cids = [], []
    for u, v, d in G.edges(data=True):
        if u in nodes and v in nodes:
            triples.append(f"({G.nodes[u]['label']}) -[{d['relation']}]-> ({G.nodes[v]['label']})")
            if d["chunk"] not in cids:
                cids.append(d["chunk"])
    return {"nodes": sorted(nodes), "triples": triples[:150], "sources": cids[:6]}


def generate_answer(s: State):
    if not s["triples"]:
        return {"answer": "I couldn't find relevant entities in the knowledge graph."}
    ctx = "\n".join(s["triples"]) + "\n\nSource passages:\n" + "\n---\n".join(chunks[c] for c in s["sources"])
    r = llm.invoke(
        "Answer the question using ONLY the knowledge graph facts and passages below. "
        "Reason across multiple hops if needed and be concise. If the answer isn't there, say so.\n\n"
        f"Graph facts:\n{ctx}\n\nQuestion: {s['question']}")
    return {"answer": r.content}


_b = StateGraph(State)
_b.add_node("extract_entities", extract_entities)
_b.add_node("retrieve_subgraph", retrieve_subgraph)
_b.add_node("generate_answer", generate_answer)
_b.add_edge(START, "extract_entities")
_b.add_edge("extract_entities", "retrieve_subgraph")
_b.add_edge("retrieve_subgraph", "generate_answer")
_b.add_edge("generate_answer", END)
pipeline = _b.compile()


def ask(q: str) -> dict:
    return pipeline.invoke({"question": q})


def graph_json():
    deg = dict(G.degree())
    return {
        "nodes": [{"id": n, "label": d["label"], "type": d["type"], "degree": deg[n]} for n, d in G.nodes(data=True)],
        "edges": [{"source": u, "target": v, "relation": d["relation"]} for u, v, d in G.edges(data=True)],
    }


def bootstrap():
    load()
    if G.number_of_nodes() == 0:
        for f in sorted(DOCS.glob("*.txt")):
            index_text(f.name, f.read_text())
