import json, os, re
import httpx
import numpy as np
from dotenv import load_dotenv
import rag

load_dotenv()
KEY = os.environ["OPENROUTER_API_KEY"]
MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-5.5")
URL = "https://openrouter.ai/api/v1/chat/completions"


async def llm(prompt: str, max_tokens=2000) -> str:
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post(URL, headers={"Authorization": f"Bearer {KEY}"},
                         json={"model": MODEL, "max_tokens": max_tokens,
                               "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


async def hypotheses(query: str, n=5):
    p = (f"Write {n} diverse hypothetical passages (2-4 sentences each) that could plausibly "
         f"answer this question, as if excerpted from a document. For each give your own "
         f"confidence 0-100 that it is correct.\nQuestion: {query}\n"
         'Reply ONLY with JSON: [{"text": "...", "confidence": 0}]')
    raw = await llm(p)
    m = re.search(r"\[.*\]", raw, re.S)
    return json.loads(m.group(0))


async def run(query: str):
    hyps = await hypotheses(query)
    vecs = rag.embed([h["text"] for h in hyps])
    scored = []
    for h, v in zip(hyps, vecs):
        hits = rag.search(v, k=3)
        ground = float(np.mean([x["score"] for x in hits])) if hits else 0.0
        ground = max(0.0, min(1.0, ground))
        self_c = max(0, min(100, float(h.get("confidence", 50)))) / 100
        scored.append({"text": h["text"], "confidence": round(100 * (0.6 * ground + 0.4 * self_c), 1),
                       "grounding": round(100 * ground, 1), "model_confidence": round(100 * self_c, 1),
                       "evidence": hits})
    scored.sort(key=lambda x: -x["confidence"])
    top3 = scored[:3]
    hits = rag.search(np.mean(vecs, axis=0), k=5)
    ctx = "\n\n".join(f"[{i+1}] ({h['source']}) {h['text']}" for i, h in enumerate(hits))
    answer = await llm(f"Answer using ONLY the context; cite [n]. If insufficient, say so.\n\n"
                       f"Context:\n{ctx}\n\nQuestion: {query}", 1000)
    return {"answer": answer, "sources": hits, "hypotheses": top3}
