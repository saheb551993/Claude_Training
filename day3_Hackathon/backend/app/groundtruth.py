"""Ground truth for Retrieval Context Recall: built-in for the test questions, user-provided for anything else."""
import json
import os
import re
import threading

from app.config import PROJECT_ROOT, get_settings

QUESTIONS = PROJECT_ROOT / "eval" / "questions.json"
_LOCK = threading.Lock()


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def _user_file():
    return get_settings().index_dir / "ground_truth.json"


def _load_user() -> dict:
    f = _user_file()
    try:
        return json.loads(f.read_text()) if f.exists() else {}
    except Exception:
        return {}


def _test_set() -> dict:
    try:
        return {norm(q["question"]): q["expected"] for q in json.loads(QUESTIONS.read_text())}
    except Exception:
        return {}


def clean(facts) -> list[str]:
    seen, out = set(), []
    for f in facts or []:
        f = str(f).strip()
        if f and f.lower() not in seen:
            seen.add(f.lower()); out.append(f)
    return out


def lookup(question: str) -> tuple[list[str], str | None]:
    """(facts, source) where source is 'test set', 'you' or None."""
    k = norm(question)
    if k in (t := _test_set()):
        return list(t[k]), "test set"
    u = _load_user().get(k)
    return (list(u["facts"]), "you") if u and u.get("facts") else ([], None)


def facts_for(question: str) -> list[str] | None:
    facts, _ = lookup(question)
    return facts or None


def put(question: str, facts) -> list[str]:
    """Save (or, with no facts, remove) user ground truth. Test questions are fixed and cannot be overridden."""
    k = norm(question)
    if k in _test_set():
        raise PermissionError("This is a test question: its ground truth is built in and cannot be changed.")
    facts = clean(facts)
    with _LOCK:
        data = _load_user()
        if facts:
            data[k] = {"question": question.strip(), "facts": facts}
        else:
            data.pop(k, None)
        f = _user_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, f)
    return facts


def saved() -> list[dict]:
    return [{"question": v["question"], "facts": v["facts"]} for v in _load_user().values()]
