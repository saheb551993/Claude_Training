import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from config import MAX_TOKENS, Hyperparams
from pipeline import run_pipeline, sample_files
from rag import answer
from steps.chunker import chunk_documents
from steps.loader import load_document, redact
from steps.vectordb import get_collection


@pytest.fixture(scope="module")
def run():
    return run_pipeline(sample_files(), Hyperparams())


def test_pipeline_trace_and_kpis(run):
    assert run["trace"] == ["load_data", "chunk", "tokenize", "embed", "index", "vector_store"]
    assert run["kpis"]["hit_rate"] >= 0.8


def test_token_limit_and_counts_match(run):
    assert all(c["n_tokens"] <= MAX_TOKENS for c in run["chunks"])
    assert get_collection().count() == len(run["chunks"])
    chunk_nodes = [n for n, d in run["graph"].nodes(data=True) if d["type"] == "Chunk"]
    assert len(chunk_nodes) == len(run["chunks"])


def test_overlap_behaviour():
    text = ". ".join(f"Sentence number {i} about tax" for i in range(30)) + "."
    docs = [{"id": "d", "source": "d.txt", "section": "s", "text": text}]
    count = lambda t: len(t.split())
    chunks = chunk_documents(docs, 20, 6, count)
    assert len(chunks) > 1
    shared = set(chunks[0]["text"].rstrip(".").split(". ")) & set(chunks[1]["text"].rstrip(".").split(". "))
    assert shared  # at least one sentence is repeated across neighbouring chunks
    with pytest.raises(ValueError):
        chunk_documents(docs, 10, 10, count)


def test_empty_input_error_path():
    r = run_pipeline([("empty.txt", b"   ")], Hyperparams())
    assert r["error"] and r["trace"] == ["load_data"]


def test_unsupported_format():
    r = run_pipeline([("x.exe", b"abc")], Hyperparams())
    assert "Unsupported" in r["error"]


def test_pii_redaction():
    t = redact("PAN ABCDE1234F, GSTIN 27ABCDE1234F1Z5, Aadhaar 1234 5678 9012")
    assert "ABCDE1234F" not in t and "REDACTED-GSTIN" in t and "REDACTED-AADHAAR" in t
    assert load_document("a.txt", b"PAN ABCDE1234F filed")[0]["text"].count("REDACTED-PAN") == 1


def test_skip_optional_steps():
    r = run_pipeline(sample_files(), Hyperparams(), skip=["tokenize", "index"])
    assert "tokenize (skipped)" in r["trace"] and r["kpis"]["graph_nodes"] == 0
    run_pipeline(sample_files(), Hyperparams())  # restore full index


def test_out_of_corpus_refusal():
    out = answer("Best pizza recipe in Mumbai", 5)
    assert out["mode"] == "refused" and "not covered" in out["answer"]


def test_edge_selection_drives_skip():
    from pipeline import EDGES, compute_skip, edge_locked
    all_on = {e: True for e in EDGES}
    assert compute_skip({}, all_on) == []
    assert compute_skip({}, {**all_on, ("chunk", "tokenize"): False}) == ["tokenize"]
    assert compute_skip({}, {**all_on, ("embed", "index"): False}) == ["index"]
    assert compute_skip({"tokenize": False}, all_on) == ["tokenize"]
    # locked edges (required chain / error exits) never cause a skip
    assert edge_locked(("load_data", "chunk")) and edge_locked(("chunk", "END"))
    assert compute_skip({}, {**all_on, ("load_data", "chunk"): False, ("chunk", "END"): False}) == []


def test_sphere_individual_edge_filter():
    from rag import load_graph
    from viz import edge_key, sphere_figure_2d
    g = load_graph()
    types = ["Document", "Chunk", "Entity"]; et = ["MENTIONS"]
    ments = [(u, v) for u, v, d in g.edges(data=True) if d["type"] == "MENTIONS"]
    count = lambda f: sum(len([x for x in t.x if x is None]) for t in f.data if t.mode == "lines" and t.name == "MENTIONS")
    full = count(sphere_figure_2d(g, types, et, set(g), set(), selected_edges=None))
    half = count(sphere_figure_2d(g, types, et, set(g), set(), selected_edges={edge_key(*e) for e in ments[: len(ments) // 2]}))
    none = count(sphere_figure_2d(g, types, et, set(g), set(), selected_edges=set()))
    assert full > half > none == 0
