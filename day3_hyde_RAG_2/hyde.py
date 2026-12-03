"""HyDE pipeline for a fuel retailer (RAG steps 5-6 + the two LLM calls).

Reads OPENROUTER_API_KEY at import time and fails to start without it.
"""
import json
import os
import re
import time

import httpx
import numpy as np
from dotenv import load_dotenv

import rag

load_dotenv()
API_KEY = os.environ["OPENROUTER_API_KEY"]  # KeyError at import = intended
MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-5.5")
URL = "https://openrouter.ai/api/v1/chat/completions"

HYPOTHESIS_TEMPERATURE = 0.7   # fixed, not exposed in the UI
GROUNDED_THRESHOLD = 0.35      # heuristic; not comparable between MiniLM and TF-IDF
MAX_QUERY_CHARS = 1000

# Editable from the Metrics tab. (min, max) bounds are enforced in set_hparams.
HPARAMS = {"num_hypotheses": 5, "top_k": 3, "retrieval_weight": 0.6, "chunk_size": 500}
BOUNDS = {"num_hypotheses": (1, 8), "top_k": (1, 8),
          "retrieval_weight": (0.0, 1.0), "chunk_size": (200, 2000)}
QUERY_LOG: list[dict] = []

HYPOTHESIS_SYSTEM_PROMPT = """You are a fuel-retail operations analyst. Given a question from a fuel retailer's \
staff (site managers, pricing analysts, ops and compliance teams), write {n} short, different hypothetical \
document passages that would answer it, as they might appear in the retailer's SOPs, pricing memos, wet-stock \
reports, compliance manuals or loyalty rules. Each passage is 2-4 sentences, written as plain document text.
Rate each passage with a confidence between 0 and 1 for how likely it is to match the real documents.
Return ONLY a JSON array, no prose: [{{"text": "...", "confidence": 0.0}}]"""

ANSWER_SYSTEM_PROMPT = """You are a fuel-retail knowledge assistant for site managers, pricing analysts and \
operations/compliance staff at a fuel and convenience-store retailer (forecourt, c-store, fuel pricing, \
wet-stock, compliance, loyalty).
Rules:
- Answer ONLY from the provided context. Cite every claim as [source: filename].
- If the context does not contain the answer, say "The uploaded documents don't cover this." Never invent prices, \
volumes, tolerances, dates or regulatory thresholds.
- For safety-critical topics (spills, underground storage tank leaks, fire, shutdowns) give only the steps written \
in the documents and tell the user to escalate to the named contact.
- Be concise and bullet-first. State units explicitly (litres or gallons, cents per litre, %)."""

INTENTS = {
    "pricing": ["price", "pricing", "rack", "margin", "competitor", "cpl", "opis"],
    "wet-stock": ["wet-stock", "wet stock", "dip", "variance", "reconcil", "tank", "shrink", "delivery"],
    "compliance": ["spill", "leak", "ust", "fire", "epa", "inspection", "shutdown", "safety"],
    "c-store": ["tobacco", "alcohol", "lottery", "id check", "age", "c-store", "store"],
    "loyalty": ["loyalty", "points", "reward", "redeem", "member"],
}
GLOSSARY = {
    "rack price": "wholesale terminal price",
    "wet-stock": "fuel inventory in tanks",
    "wet stock": "fuel inventory in tanks",
    "ust": "underground storage tank",
    "forecourt": "fuel dispensing area",
    "cpl": "cents per litre",
}


# ---- Step 5a: query intake, PII scrub, intent tag --------------------------
def scrub_pii(text: str) -> str:
    text = re.sub(r"\b(?:\d[ -]?){13,19}\b", "[CARD]", text)
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", text)
    return re.sub(r"\+?\d[\d ()-]{8,}\d", "[PHONE]", text)


def tag_intent(q: str) -> str:
    ql = q.lower()
    # word-start match so "ust" doesn't fire inside "australia"; stems like "reconcil" still match
    scores = {k: sum(bool(re.search(r"\b" + re.escape(w), ql)) for w in ws) for k, ws in INTENTS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "other"


def prepare_query(query: str) -> tuple[str, str, str]:
    query = " ".join((query or "").split())
    if not query:
        raise ValueError("Query is empty")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"Query longer than {MAX_QUERY_CHARS} characters")
    clean = scrub_pii(query)
    intent = tag_intent(clean)
    glossed = [f"{k} = {v}" for k, v in GLOSSARY.items() if re.search(r"\b" + re.escape(k) + r"\b", clean.lower())]
    enriched = clean + (f" (terms: {'; '.join(glossed)})" if glossed else "")
    return clean, intent, enriched


# ---- LLM calls --------------------------------------------------------------
def _chat(system: str, user: str, temperature: float) -> str:
    r = httpx.post(URL, timeout=90,
                   headers={"Authorization": f"Bearer {API_KEY}"},
                   json={"model": MODEL, "temperature": temperature,
                         "messages": [{"role": "system", "content": system},
                                      {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def hypotheses(question: str, n: int) -> list[dict]:
    """LLM call 1. Regex-extracts a JSON array; no retry, so bad output raises."""
    raw = _chat(HYPOTHESIS_SYSTEM_PROMPT.format(n=n), question, HYPOTHESIS_TEMPERATURE)
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        raise ValueError("Hypothesis reply contained no JSON array")
    items = json.loads(m.group(0))
    out = [{"text": str(i["text"]), "model_confidence": min(1.0, max(0.0, float(i.get("confidence", 0.5))))}
           for i in items if isinstance(i, dict) and i.get("text")]
    if not out:
        raise ValueError("Hypothesis array was empty")
    return out


# ---- Pipeline ---------------------------------------------------------------
def run(query: str) -> dict:
    t0 = time.perf_counter()
    clean, intent, enriched = prepare_query(query)
    hp = dict(HPARAMS)

    # Step 5: HyDE transform -> hypotheses -> embeddings
    hyps = hypotheses(enriched, hp["num_hypotheses"])
    vecs = rag.embed([h["text"] for h in hyps])

    # Step 6: per-hypothesis retrieval + confidence scoring
    w = hp["retrieval_weight"]
    for h, v in zip(hyps, vecs):
        ev = rag.retrieve(v, hp["top_k"])
        grounding = max((e["similarity"] for e in ev), default=0.0)
        h.update(grounding=grounding, evidence=ev,
                 confidence=w * grounding + (1 - w) * h["model_confidence"])
    top = sorted(hyps, key=lambda h: -h["confidence"])[:3]

    # Final retrieval with the mean hypothesis embedding
    final = rag.retrieve(vecs.mean(axis=0), hp["top_k"])
    context = "\n\n".join(f"[source: {c['source']}]\n{c['text']}" for c in final)

    # LLM call 2: grounded answer
    answer = _chat(ANSWER_SYSTEM_PROMPT, f"Context:\n{context}\n\nQuestion: {clean}", 0.2)

    top_sim = max((c["similarity"] for c in final), default=0.0)
    latency = time.perf_counter() - t0
    QUERY_LOG.append({"latency": latency, "top_similarity": top_sim,
                      "avg_confidence": float(np.mean([h["confidence"] for h in top])),
                      "grounded": top_sim >= GROUNDED_THRESHOLD})
    return {"answer": answer, "intent": intent,
            "sources": sorted({c["source"] for c in final}),
            "hypotheses": [{"text": h["text"], "confidence": h["confidence"],
                            "grounding": h["grounding"], "model_confidence": h["model_confidence"],
                            "evidence": h["evidence"]} for h in top]}


# ---- Metrics tab ------------------------------------------------------------
def set_hparams(new: dict) -> bool:
    """Validate and apply. Returns True if chunk_size changed (caller must rebuild the index)."""
    clean = {}
    for k, v in new.items():
        if k not in HPARAMS:
            raise ValueError(f"Unknown hyperparameter: {k}")
        lo, hi = BOUNDS[k]
        v = float(v) if k == "retrieval_weight" else int(v)
        if not lo <= v <= hi:
            raise ValueError(f"{k} must be between {lo} and {hi}")
        clean[k] = v
    changed = "chunk_size" in clean and clean["chunk_size"] != HPARAMS["chunk_size"]
    HPARAMS.update(clean)
    return changed


def metrics() -> dict:
    n = len(QUERY_LOG)
    avg = lambda key: float(np.mean([q[key] for q in QUERY_LOG])) if n else None
    return {"hyperparameters": dict(HPARAMS), "bounds": BOUNDS,
            "embedder": rag.embedder_name, "grounded_threshold": GROUNDED_THRESHOLD,
            "kpis": {"queries": n,
                     "avg_confidence": avg("avg_confidence"),
                     "avg_similarity": avg("top_similarity"),
                     "grounded_rate": (sum(q["grounded"] for q in QUERY_LOG) / n) if n else None,
                     "avg_latency_s": avg("latency")}}
