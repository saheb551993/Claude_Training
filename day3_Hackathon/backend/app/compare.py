"""Run all three engines on one question and score each."""
from concurrent.futures import ThreadPoolExecutor

from app.engines import run_engine
from app.evaluation import faithfulness, retrieval_context_recall
from app import groundtruth

ENGINES = ("standard", "hyde", "graph")


def compare(question: str, area: str, restrict: bool = False, judge: bool = True) -> dict:
    truth, source = groundtruth.lookup(question)

    def one(engine: str) -> dict:
        try:
            r = run_engine(engine, question, area, restrict)
            return {"engine": engine, "answer": r["answer"], "sources": r["sources"], "timings_ms": r["timings_ms"],
                    "usage": r["usage"], "loops": r.get("loops", 0), "seeds": r.get("seeds", []),
                    "faithfulness": faithfulness(r["answer"], r["retrieved"]) if judge else None,
                    "rcr": retrieval_context_recall(truth, r["retrieved"]) if truth else None}
        except Exception as e:
            return {"engine": engine, "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(3) as ex:
        results = dict(zip(ENGINES, ex.map(one, ENGINES)))
    ok = {k: v for k, v in results.items() if "error" not in v}

    def best(key, lowest=False):
        vals = {k: v[key] for k, v in ok.items() if v.get(key) is not None}
        if not vals:
            return []
        target = (min if lowest else max)(vals.values())
        return [k for k, v in vals.items() if abs(v - target) < 1e-9]

    return {"question": question, "ground_truth": truth or None, "ground_truth_source": source if truth else None,
            "results": results,
            "summary": {"fastest": best_total(ok), "most_faithful": best("faithfulness"), "best_recall": best("rcr")}}


def best_total(ok: dict) -> list[str]:
    if not ok:
        return []
    m = min(v["timings_ms"]["total"] for v in ok.values())
    return [k for k, v in ok.items() if v["timings_ms"]["total"] == m]
