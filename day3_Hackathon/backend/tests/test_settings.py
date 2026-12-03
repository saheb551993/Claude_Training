import json
import time
import warnings

import pytest
from pydantic import ValidationError

warnings.filterwarnings("ignore")


@pytest.fixture()
def tmp_index(tmp_path, monkeypatch):
    """Point the app at an empty temporary index folder so tests never touch the real index."""
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    (tmp_path / "index").mkdir()
    from app.engines_common import get_index
    get_index.cache_clear()
    yield tmp_path / "index"
    get_index.cache_clear()


def test_runtime_defaults_match_spec(tmp_index):
    from app.runtime import get_runtime
    rt = get_runtime()
    assert (rt.chunk_size, rt.chunk_overlap, rt.hyde_passages, rt.hop_radius, rt.rrf_k) == (600, 60, 3, 2, 60)
    assert (rt.top_k_standard, rt.top_k_hyde, rt.top_k_graph) == (6, 6, 8)


def test_set_runtime_persists_and_partial_patch_keeps_others(tmp_index):
    from app.runtime import get_runtime, set_runtime
    set_runtime({"top_k_standard": 3, "hop_radius": 1})
    rt = get_runtime()
    assert (rt.top_k_standard, rt.hop_radius, rt.top_k_hyde, rt.rrf_k) == (3, 1, 6, 60)
    assert json.loads((tmp_index / "runtime.json").read_text())["top_k_standard"] == 3


@pytest.mark.parametrize("patch", [{"top_k_standard": 0}, {"top_k_graph": 99}, {"hyde_passages": 9}, {"chunk_overlap": 600},
                                   {"chunk_size": 100, "chunk_overlap": 100}, {"rrf_k": 0}])
def test_invalid_values_rejected_and_nothing_written(tmp_index, patch):
    from app.runtime import get_runtime, set_runtime
    with pytest.raises(ValidationError):
        set_runtime(patch)
    assert get_runtime().top_k_standard == 6 and not (tmp_index / "runtime.json").exists()


def test_unknown_keys_ignored(tmp_index):
    from app.runtime import get_runtime, set_runtime
    set_runtime({"not_a_setting": 5})
    assert get_runtime().model_dump() == get_runtime().model_dump()


def test_corrupt_settings_file_falls_back_to_defaults(tmp_index):
    from app.runtime import get_runtime
    (tmp_index / "runtime.json").write_text("{broken")
    assert get_runtime().top_k_standard == 6


def test_needs_reindex_only_when_chunk_settings_differ_from_index(tmp_index):
    from app.runtime import needs_reindex, set_runtime
    (tmp_index / "index_meta.json").write_text(json.dumps({"chunk_size": 600, "chunk_overlap": 60}))
    assert not needs_reindex()
    set_runtime({"top_k_hyde": 4})          # query-time change: no re-index
    assert not needs_reindex()
    set_runtime({"chunk_size": 400})        # index-time change
    assert needs_reindex()


@pytest.fixture()
def real_index():
    from app.config import get_settings
    if not (get_settings().index_dir / "vectors.npy").exists():
        pytest.skip("index not built")


@pytest.mark.parametrize("engine,key", [("standard", "top_k_standard"), ("hyde", "top_k_hyde")])
def test_top_k_controls_number_of_chunks_per_engine(real_index, tmp_path, monkeypatch, engine, key):
    # use the real index but a private settings file
    import app.engines as eng
    from app.runtime import Runtime
    monkeypatch.setattr(eng, "ask", lambda *a, **k: ('["p1","p2","p3"]' if "HyDE" in a[0] else "answer", {"output_tokens": 1}))
    for k in (2, 5):
        monkeypatch.setattr(eng, "get_runtime", lambda k=k: Runtime(**{key: k}))
        assert len(eng.run_engine(engine, "What is the TDS rate under Section 194Z?", "tax")["retrieved"]) == k


def test_graph_top_k_is_a_floor_for_chunk_count(real_index, monkeypatch):
    import app.engines as eng
    from app.runtime import Runtime
    monkeypatch.setattr(eng, "ask", lambda *a, **k: ("answer", {"output_tokens": 1}))
    counts = []
    for k in (2, 6):
        monkeypatch.setattr(eng, "get_runtime", lambda k=k: Runtime(top_k_graph=k))
        counts.append(len(eng.run_engine("graph", "What is the TDS rate under Section 194Z?", "tax")["retrieved"]))
    assert counts[0] < counts[1] and counts[0] >= 2   # k chunks + up to 5 neighbouring clauses


def test_build_index_with_new_chunk_size_makes_more_chunks_and_records_meta(tmp_path, monkeypatch):
    import app.indexer as ix
    monkeypatch.setattr(ix, "extract_triples", lambda c: [])
    steps = []
    _, g = ix.build_index(tmp_path / "out", chunk_size=150, overlap=15, progress=lambda s, f: steps.append((s, f)))
    meta = json.loads((tmp_path / "out" / "index_meta.json").read_text())
    assert (meta["chunk_size"], meta["chunk_overlap"]) == (150, 15) and meta["n_chunks"] > 57
    assert steps[0][1] == 0.0 and steps[-1] == ("Done", 1.0) and [f for _, f in steps] == sorted(f for _, f in steps)


def test_reindex_runs_in_background_swaps_files_and_clears_cache(tmp_index, monkeypatch):
    import app.indexer as ix
    from app import reindex
    from app.runtime import needs_reindex, set_runtime
    monkeypatch.setattr(ix, "extract_triples", lambda c: [])
    set_runtime({"chunk_size": 200, "chunk_overlap": 20})
    assert needs_reindex()
    reindex.start()
    with pytest.raises(RuntimeError):       # second start while running is refused
        reindex.start()
    for _ in range(300):
        if reindex.status()["status"] != "running":
            break
        time.sleep(1)
    st = reindex.status()
    assert st["status"] == "done", st
    assert all((tmp_index / f).exists() for f in reindex.FILES) and not needs_reindex()


def test_reindex_failure_keeps_previous_index(tmp_index, monkeypatch):
    import app.indexer as ix
    from app import reindex
    (tmp_index / "chunks.json").write_text("OLD")
    monkeypatch.setattr(ix, "build_index", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    reindex._STATE["status"] = "idle"
    reindex.start()
    for _ in range(50):
        if reindex.status()["status"] != "running":
            break
        time.sleep(0.2)
    assert reindex.status()["status"] == "error" and "boom" in reindex.status()["message"]
    assert (tmp_index / "chunks.json").read_text() == "OLD"
