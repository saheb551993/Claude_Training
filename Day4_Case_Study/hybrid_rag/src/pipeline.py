from . import config
from .ingest import ingest
from .chunking import chunk_documents
from .embedding import Embedder
from .indexing import DualIndex
from .retrieval import KnowledgeGraph, HybridRetriever
from .agent import SupportAgent
import pickle, json, os
from .lc.kg import KG
from .lc.pipelines import Pipelines

def build(data_dir=config.DATA_DIR, store=config.STORE_DIR, emb=None):
    docs = ingest(data_dir)
    emb = emb or Embedder()
    chunks = chunk_documents(docs, emb.embed_text)
    images = [d for d in docs if d.doc_type == "image"]
    ivec = emb.embed_images([d.images[0] for d in images]) if images else None
    idx = DualIndex(store); idx.build(chunks, emb.embed_text([c.text for c in chunks]), images, ivec)
    graph = KnowledgeGraph().build(chunks, docs)
    tmp = store / "graph.pkl.tmp"
    with open(tmp, "wb") as f: pickle.dump(graph, f)
    os.replace(tmp, store / "graph.pkl")
    (store / "meta.json").write_text(json.dumps({"embedding_model": emb.name, "dim": emb.dim}))
    kg = KG().build(chunks, docs); kg.save(store)
    return _wrap(SupportAgent(HybridRetriever(idx, emb, graph)), kg)

def _wrap(agent, kg):
    agent.kg, agent.pipes = kg, Pipelines(agent, kg)
    return agent

def load(store=config.STORE_DIR):
    idx = DualIndex(store).load()
    emb = Embedder()
    meta = json.loads((store / "meta.json").read_text())
    if meta["embedding_model"] != emb.name or meta["dim"] != emb.dim:
        raise RuntimeError(f"index was built with {meta['embedding_model']} ({meta['dim']}d) but current embedder is "
                           f"{emb.name} ({emb.dim}d); re-ingest.")
    with open(store / "graph.pkl", "rb") as f: graph = pickle.load(f)  # store/ is locally built and trusted
    return _wrap(SupportAgent(HybridRetriever(idx, emb, graph)), KG.load(store))
