"""Graph RAG step: knowledge-graph build (LLM extraction via OpenRouter, rule-based fallback) + traversal."""
import json, os, re, time, pickle
import networkx as nx
from .. import config
from ..chunking import ENTITY_LEXICON

KINDS = {"Drug": ["warfarin", "ibuprofen", "aspirin", "metformin", "lisinopril", "acetaminophen", "potassium supplements"],
         "Condition": ["atrial fibrillation", "type 2 diabetes", "hypertension", "renal impairment", "pain", "hyperkalemia"],
         "Procedure": ["mri", "ct scan", "contrast ct", "hba1c test"],
         "Policy": ["plan gold", "prior authorization", "pre-authorization", "out-of-network", "consent", "audit", "breach"]}
LEX = {k: set(v) | set(ENTITY_LEXICON.get(k, [])) for k, v in KINDS.items()}
CODE = [("ICD10", re.compile(r"\b[A-TV-Z]\d{2}(?:\.\d{1,2})?\b")), ("CPT", re.compile(r"\bCPT (\d{5})\b")),
        ("Protocol", re.compile(r"\b(?:CP-\d{3}|CL-\d|HIPAA-\d|DISHA-\d|SOP [Cc]lause \d+\.\d+)\b")),
        ("ReasonCode", re.compile(r"\b[D]-\d{2}\b"))]
_LEX_RE = [(k, e, re.compile(r"\b" + re.escape(e) + r"s?\b", re.I)) for k, v in LEX.items() for e in v]

def rule_entities(text):
    out = {}
    for k, e, p in _LEX_RE:
        if p.search(text): out[e] = k
    for k, p in CODE:
        for m in p.finditer(text):
            name = (m.group(1) and f"cpt {m.group(1)}") if k == "CPT" else m.group(0)
            out[name.lower()] = k
    return out

def _section_id(text):
    m = CODE[2][1].search(text.split(":", 1)[0])
    return m.group(0).lower() if m else None

def rule_triples(chunk):
    """Sentence-level relations from cue words; no LLM. Returns [(a, rel, b)]."""
    tr, sec = [], _section_id(chunk.text)
    for s in re.split(r"(?<=[.!?])\s+", chunk.text):
        ents = list(rule_entities(s))
        if len(ents) < 2: continue
        low = s.lower()
        rel = ("contraindicated_with" if "contraindicated" in low or "should not be combined" in low or "avoid combining" in low else
               "requires" if "require" in low else "supports" if "support" in low else
               "preferred_for" if "preferred" in low else "related_to")
        for b in ents[1:]: tr.append((ents[0], rel, b))
    if sec:
        for e in rule_entities(chunk.text):
            if e != sec: tr.append((sec, "covers", e))
        for ref in re.findall(r"[Ss]ee (CP-\d+|SOP [Cc]lause \d+\.\d+)|per (SOP [Cc]lause \d+\.\d+)|under (HIPAA-\d)|(HIPAA-\d)|(CL-\d)", chunk.text):
            for r in ref:
                if r and r.lower() != sec: tr.append((sec, "references", r.lower()))
    return tr

def _llm_triples(chunk):
    """LangChain ChatOpenAI via OpenRouter -> [(a, rel, b)] (+ kinds). None if unavailable."""
    key = os.getenv("OPENROUTER_API_KEY")
    if not key: return None
    from langchain_openai import ChatOpenAI
    g = config.cfg["generation"]
    llm = ChatOpenAI(model=g["llm_model"], api_key=key, base_url=g["base_url"], temperature=0, timeout=30, max_retries=1)
    msg = ("Extract entities and relations from this healthcare text. Reply with JSON only: "
           '{"entities":[{"name":"","type":"Drug|Condition|Procedure|Policy|ICD10|CPT|Protocol"}],'
           '"relations":[{"a":"","rel":"snake_case_verb","b":""}]}\n\nTEXT:\n' + chunk.text[:2000])
    try:
        raw = llm.invoke(msg).content
        d = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        return ([(e["name"].lower(), e["type"]) for e in d.get("entities", [])],
                [(r["a"].lower(), r["rel"].lower(), r["b"].lower()) for r in d.get("relations", [])])
    except Exception:
        return None

class KG:
    """Entity graph: entity nodes + typed entity-entity edges + entity -> chunk links."""
    def __init__(self):
        self.g = nx.MultiDiGraph(); self.stats = {}

    def build(self, chunks, docs, use_llm=None):
        use_llm = (os.getenv("KG_EXTRACT", "llm") != "rules") if use_llm is None else use_llm
        t0, llm_calls = time.perf_counter(), 0
        for c in chunks:
            ents, tri = dict((e, k) for e, k in rule_entities(c.text).items()), rule_triples(c)
            res = _llm_triples(c) if use_llm else None
            if res:
                llm_calls += 1; ents.update(dict(res[0])); tri += res[1]
            sec = _section_id(c.text)
            if sec: ents[sec] = "Protocol"
            self.g.add_node(c.id, kind="chunk", source=c.source)
            for e, k in ents.items():
                self.g.add_node(e, kind=k); self.g.add_edge(e, c.id, rel="mentioned_in")
            for a, r, b in tri:
                for x in (a, b):
                    if x not in self.g: self.g.add_node(x, kind="Entity")
                self.g.add_edge(a, b, rel=r)
        for d in docs:
            rel = d.metadata.get("relations")
            if not rel: continue
            drug = d.metadata["drug"]; self.g.add_node(drug, kind="Drug")
            for o in rel["contraindicated_with"]:
                for x in (drug, o):
                    if x not in self.g: self.g.add_node(x, kind="Drug")
                self.g.add_edge(drug, o, rel="contraindicated_with"); self.g.add_edge(o, drug, rel="contraindicated_with")
            for cond in rel["treats"]:
                if cond not in self.g: self.g.add_node(cond, kind="Condition")
                self.g.add_edge(drug, cond, rel="treats")
        n_ent = sum(1 for _, d in self.g.nodes(data=True) if d["kind"] != "chunk")
        self.stats = {"seconds": round(time.perf_counter() - t0, 2), "llm_calls": llm_calls, "entities": n_ent,
                      "relations": sum(1 for _, _, d in self.g.edges(data=True) if d["rel"] != "mentioned_in"),
                      "extractor": "llm" if llm_calls else "rules"}
        return self

    def link(self, text):
        """Entity linking: query text -> KG entity node ids (whole-word match of any known entity name)."""
        if not hasattr(self, "_names"):
            self._names = [(n, re.compile(r"\b" + re.escape(n) + r"s?\b", re.I)) for n, d in self.g.nodes(data=True)
                           if d["kind"] != "chunk" and len(n) >= 4]
        return [n for n, p in self._names if p.search(text)]

    def save(self, store):
        tmp = store / "kg.pkl.tmp"
        with open(tmp, "wb") as f: pickle.dump(self, f)
        os.replace(tmp, store / "kg.pkl")

    @staticmethod
    def load(store):
        with open(store / "kg.pkl", "rb") as f: return pickle.load(f)  # locally built, trusted

    def view(self, max_nodes=250):
        """Entity-only subgraph for the 3D explorer."""
        ents = [n for n, d in self.g.nodes(data=True) if d["kind"] != "chunk"]
        deg = sorted(ents, key=lambda n: -self.g.degree(n))[:max_nodes]; keep = set(deg)
        edges = [{"id": f"{a}|{r['rel']}|{b}", "source": a, "target": b, "rel": r["rel"]}
                 for a, b, r in self.g.edges(data=True) if a in keep and b in keep and r["rel"] != "mentioned_in"]
        return {"nodes": [{"id": n, "kind": self.g.nodes[n]["kind"], "chunks": sum(1 for _, m in self.g.out_edges(n) if self.g.nodes[m]["kind"] == "chunk")} for n in deg],
                "edges": edges, "stats": self.stats}

    def traverse(self, seeds, hops=2, off_nodes=(), off_edges=()):
        """Cypher-like multi-hop expansion: MATCH (s)-[*1..hops]-(e) over entity-entity edges.
        Returns ({chunk_id: (best_hop, n_seeds_connected)}, visited entity paths)."""
        off_nodes, off_edges = set(off_nodes), set(off_edges)
        found, paths = {}, []
        for s in seeds:
            if s not in self.g or s in off_nodes: continue
            frontier, seen = [(s, [s])], {s}
            for h in range(hops + 1):
                nxt = []
                for n, path in frontier:
                    for _, m, d in self.g.out_edges(n, data=True):
                        if d["rel"] == "mentioned_in":
                            if self.g.nodes[m]["kind"] == "chunk":
                                b, k = found.get(m, (h, set())); k.add(s); found[m] = (min(b, h), k)
                        elif h < hops and m not in seen and m not in off_nodes and f"{n}|{d['rel']}|{m}" not in off_edges:
                            seen.add(m); nxt.append((m, path + [f"-[{d['rel']}]->", m]))
                    # undirected reach for relations stored one way
                    for m, _, d in self.g.in_edges(n, data=True):
                        if d["rel"] not in ("mentioned_in",) and h < hops and m not in seen and m not in off_nodes \
                           and f"{m}|{d['rel']}|{n}" not in off_edges and self.g.nodes[m]["kind"] != "chunk":
                            seen.add(m); nxt.append((m, path + [f"<-[{d['rel']}]-", m]))
                paths += [p for _, p in nxt if len(p) > 1]
                frontier = nxt
        return {c: (h, len(k)) for c, (h, k) in found.items()}, paths[:30]
