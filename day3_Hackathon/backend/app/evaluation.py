"""KPI harness: RCR, faithfulness (LLM judge), entity-resolution accuracy, latency."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings
from app.engines import run_engine
from app.engines_common import get_index
from app.indexer import ALIASES, normalise_entity
from app.runtime import get_runtime, read_index_meta
from app.llm import ask, parse_json, strip_footer

QUESTIONS = PROJECT_ROOT / "eval" / "questions.json"
RESULTS = PROJECT_ROOT / "data" / "index" / "benchmark.json"
SPEC_LATENCY = {"standard": 450, "hyde": 1200, "graph": 850}


def _norm(t: str) -> str:
    return re.sub(r"[\s,]+", " ", t.lower())


def retrieval_context_recall(expected: list[str], chunk_ids: list[str]) -> float:
    """% of ground-truth facts present in the retrieved chunks."""
    idx = get_index()
    text = _norm(" ".join(idx.chunks[idx.by_id[c]]["text"] for c in chunk_ids))
    return round(sum(_norm(e) in text for e in expected) / max(len(expected), 1), 3)


JUDGE_SYS = ("You are a strict auditor. Given CONTEXT and an ANSWER, list the factual claims in the ANSWER and decide which are "
             'directly supported by the CONTEXT. Reply ONLY JSON: {"supported": int, "total": int}. '
             "Statements that disclose a gap/unknown count as supported.")


def faithfulness(answer: str, chunk_ids: list[str]) -> float | None:
    idx = get_index()
    ctx = "\n\n".join(idx.chunks[idx.by_id[c]]["text"] for c in chunk_ids)
    try:
        text, _ = ask(JUDGE_SYS, f"CONTEXT:\n{ctx}\n\nANSWER:\n{strip_footer(answer)}", max_tokens=1200)
        r = parse_json(text)
        return round(min(1.0, r["supported"] / max(r["total"], 1)), 3)
    except Exception:
        return None  # judge failed: excluded from the average


def entity_resolution_accuracy() -> float:
    """Gold: every alias group must resolve to ONE canonical node and no alias may survive as a separate node."""
    g = get_index().graph
    nodes_l = {n.lower() for n in g.nodes}
    checks = []
    for canon, aliases in ALIASES.items():
        present = canon in g.nodes or canon.lower() in nodes_l
        if not present:
            continue  # entity not in corpus graph: nothing to resolve
        for a in aliases:
            if a == canon.lower():
                continue
            checks.append(normalise_entity(a) == canon and a not in nodes_l)
    return round(sum(checks) / max(len(checks), 1), 3)


def _run_one(args):
    q, engine = args
    try:
        r = run_engine(engine, q["question"], q["area"])
        return {"answer": r["answer"], "rcr": retrieval_context_recall(q["expected"], r["retrieved"]),
                "faithfulness": faithfulness(r["answer"], r["retrieved"]), "latency_ms": r["timings_ms"]["total"],
                "timings_ms": r["timings_ms"], "output_tokens": r["usage"].get("output_tokens")}
    except Exception as e:
        return {"answer": f"ERROR: {type(e).__name__}: {e}", "rcr": 0.0, "faithfulness": None, "latency_ms": None,
                "timings_ms": {}, "output_tokens": None}


def run_benchmark(workers: int = 6) -> dict:
    questions = json.loads(QUESTIONS.read_text())
    engines = ["standard", "hyde", "graph"]
    jobs = [(q, e) for q in questions for e in engines]
    with ThreadPoolExecutor(workers) as ex:
        outs = list(ex.map(_run_one, jobs))
    rows = [{"id": q["id"], "question": q["question"], "type": q["type"], "expected": q["expected"], "results": {}} for q in questions]
    by_id = {r["id"]: r for r in rows}
    for (q, e), o in zip(jobs, outs):
        by_id[q["id"]]["results"][e] = o
    summary = {}
    for e in engines:
        rs = [r["results"][e] for r in rows]
        def avg(k):
            v = [x[k] for x in rs if x[k] is not None]
            return round(sum(v) / len(v), 3) if v else None
        summary[e] = {"rcr": avg("rcr"), "faithfulness": avg("faithfulness"), "latency_ms": avg("latency_ms")}
    summary["graph"]["entity_resolution_accuracy"] = entity_resolution_accuracy()
    by_type = {}
    for t in {r["type"] for r in rows}:
        by_type[t] = {e: round(sum(r["results"][e]["rcr"] for r in rows if r["type"] == t) /
                               max(sum(1 for r in rows if r["type"] == t), 1), 3) for e in engines}
    result = {"rows": rows, "summary": summary, "rcr_by_question_type": by_type, "spec_claims": {"latency_ms": SPEC_LATENCY},
              "model": get_settings().llm_model, "settings": get_runtime().model_dump(), "index": read_index_meta()}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(result, indent=1))
    return result


def load_last() -> dict | None:
    if not Path(RESULTS).exists():
        return None
    d = json.loads(RESULTS.read_text())
    now, saved = get_runtime().model_dump(), d.get("settings")
    d["settings_now"] = now
    d["changed_settings"] = {k: [saved.get(k), now[k]] for k in now if saved.get(k) != now[k]} if saved else None
    d["stale"] = bool(d["changed_settings"]) if saved else None   # None = produced before settings were recorded
    return d
