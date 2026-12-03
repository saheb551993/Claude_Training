"""Auto-tuner: sweeps hyperparameters against eval_set.json and recommends the best setting.

Run from the repo root:  python3 tune.py [--workers 4] [--apply http://127.0.0.1:8001]

Why correctness is scored separately: the app's confidence is partly the LLM's own
self-rating, so maximising it alone could "improve" the number without improving answers.
retrieval_weight and the grounded threshold are NOT tuned, because changing them changes
the score's definition rather than the quality of the system.

Selection rule: among configs whose correctness is within 0.05 of the best and whose mean
latency is under LATENCY_LIMIT, pick the highest average confidence.
"""
import argparse
import itertools
import json
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

import hyde
import rag

LATENCY_LIMIT = 10.0
GRID = {"chunk_size": [300, 500, 800], "top_k": [2, 3, 4], "num_hypotheses": [3, 5]}
REFUSAL = ("don't cover", "do not cover", "don’t cover", "not covered", "doesn't cover")


def load_docs():
    for p in sorted(pathlib.Path("sample_docs").glob("*.txt")):
        rag.docs[p.name] = p.read_text()


def score_item(item: dict) -> float:
    """1.0 = right source cited and all key facts present (or correct refusal)."""
    try:
        d = hyde.run(item["q"])
    except Exception:  # malformed hypothesis JSON, HTTP error, etc.
        return 0.0
    ans = d["answer"].lower()
    if item.get("refusal"):
        return 1.0 if any(r in ans for r in REFUSAL) else 0.0
    src = 1.0 if item["source"] in d["sources"] else 0.0
    facts = item["facts"]
    hit = sum(any(alt.lower() in ans for alt in alts) for alts in facts) / len(facts)
    return 0.5 * src + 0.5 * hit


def evaluate(cfg: dict, items: list[dict], workers: int) -> dict:
    hyde.HPARAMS.update(cfg)
    rag._rebuild(cfg["chunk_size"])
    hyde.QUERY_LOG.clear()
    with ThreadPoolExecutor(workers) as ex:
        scores = list(ex.map(score_item, items))
    k = hyde.metrics()["kpis"]
    return {"cfg": cfg, "correctness": sum(scores) / len(scores),
            "confidence": k["avg_confidence"], "similarity": k["avg_similarity"],
            "grounded_rate": k["grounded_rate"], "latency": k["avg_latency_s"],
            "answered": k["queries"], "total": len(items)}


def pick_best(results: list[dict]):
    ok = [r for r in results if r["latency"] is not None]
    top = max(r["correctness"] for r in ok)
    fast = [r for r in ok if r["correctness"] >= top - 0.05 and r["latency"] < LATENCY_LIMIT]
    pool = fast or [r for r in ok if r["correctness"] >= top - 0.05]  # relax latency if none qualify
    return max(pool, key=lambda r: r["confidence"]), bool(fast)


def fmt(r: dict) -> str:
    c = r["cfg"]
    return (f"chunk={c['chunk_size']:<4} k={c['top_k']} hyp={c['num_hypotheses']} | "
            f"correct {r['correctness']:.0%}  conf {r['confidence']:.0%}  sim {r['similarity']:.0%}  "
            f"grounded {r['grounded_rate']:.0%}  latency {r['latency']:.1f}s  ({r['answered']}/{r['total']} ok)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--apply", help="base URL of a running app to POST the best config to")
    args = ap.parse_args()

    items = json.load(open("eval_set.json"))
    load_docs()
    baseline_cfg = dict(hyde.HPARAMS)
    keys = list(GRID)
    configs = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    # baseline (chunk=500, k=3, hyp=5) is inside the grid, so it gets measured too

    results, t0 = [], time.time()
    for i, c in enumerate(configs, 1):
        r = evaluate(c, items, args.workers)
        results.append(r)
        print(f"[{i}/{len(configs)}] {fmt(r)}", flush=True)

    best, met_latency = pick_best(results)
    base = next(r for r in results if all(r["cfg"][k] == baseline_cfg[k] for k in keys))
    print(f"\nBaseline: {fmt(base)}\nBest:     {fmt(best)}")
    if not met_latency:
        print(f"NOTE: no config met latency < {LATENCY_LIMIT}s with near-top correctness.")

    # Re-measure the winner sequentially, since parallel runs can distort latency.
    print("\nSequential re-check of the best config...", flush=True)
    final = evaluate(best["cfg"], items, workers=1)
    print(f"Verified: {fmt(final)}")

    json.dump({"baseline": base, "best": best, "verified": final, "all": results,
               "minutes": round((time.time() - t0) / 60, 1)}, open("tune_results.json", "w"), indent=2)
    print("Wrote tune_results.json")

    if args.apply:
        r = httpx.post(args.apply.rstrip("/") + "/config", json=best["cfg"], timeout=60)
        print("Applied to running app" if r.is_success else f"Apply failed: {r.text}")
