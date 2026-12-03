import warnings

import pytest

warnings.filterwarnings("ignore")

from app.engines_common import rrf  # noqa: E402
from app.indexer import normalise_entity  # noqa: E402
from app.llm import ensure_footer, strip_footer, system_prompt  # noqa: E402


def test_system_prompt_contains_costar_guardrail_and_exact_footer_rule():
    for area, marker in [("tax", "exact Section/Rule numbers"), ("grc", "flag non-compliance penalties"),
                         ("deals", "indemnities")]:
        p = system_prompt(area)
        assert "C (Context)" in p and "R (Response)" in p and marker in p
        assert "*Estimated Output Tokens: ~[NUMBER] tokens*" in p
        assert "Count the total characters (including spaces and punctuation) and divide by 4." in p


def test_footer_added_when_missing_and_kept_when_present():
    out = ensure_footer("Some answer text")
    assert out.endswith("tokens*") and "\n---\n*Estimated Output Tokens: ~" in out
    assert ensure_footer(out) == out


def test_strip_footer_removes_only_footer():
    out = ensure_footer("Body with --- inside\n\nmore")
    assert strip_footer(out) == "Body with --- inside\n\nmore"


def test_rrf_fuses_and_prefers_items_ranked_high_in_multiple_lists():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    order = [i for i, _ in fused]
    assert order[0] == 1 and set(order) == {1, 2, 3, 4}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


@pytest.mark.parametrize("alias", ["CBDT", "Income Tax Department", "Tax Authority", "Central Board of Direct Taxes"])
def test_cbdt_aliases_resolve_to_one_node(alias):
    assert normalise_entity(alias) == "CBDT"


def test_unknown_entity_is_kept_and_target_alias_maps_to_zenith():
    assert normalise_entity("Section 194Z") == "Section 194Z"
    assert normalise_entity("the Target") == "Zenith Components Pvt Ltd"


def test_built_index_is_consistent():
    from app.config import get_settings
    if not (get_settings().index_dir / "vectors.npy").exists():
        pytest.skip("index not built")
    from app.engines_common import get_index
    idx = get_index()
    assert idx.vectors.shape == (len(idx.chunks), 1024)
    assert all(c["meta"]["practice_area"] in {"tax", "grc", "deals"} for c in idx.chunks)
    # chunk size respects the 600-token limit
    from app.indexer import get_tokenizer
    tok = get_tokenizer()
    assert max(len(tok.encode(c["text"], add_special_tokens=False)) for c in idx.chunks) <= 620


def test_rcr_metric():
    from app.config import get_settings
    if not (get_settings().index_dir / "vectors.npy").exists():
        pytest.skip("index not built")
    from app.engines_common import get_index
    from app.evaluation import retrieval_context_recall
    idx = get_index()
    cid = next(c["chunk_id"] for c in idx.chunks if "68,67,000" in c["text"])
    assert retrieval_context_recall(["68,67,000", "not-in-corpus-xyz"], [cid]) == 0.5


def test_resolve_disabled_edges_skip_target_stage_and_loop_edge_only_turns_loop_off():
    from app.engines import _resolve_disabled
    nodes, loop_off = _resolve_disabled(["rerank"], ["bm25>graph", "check>graph", "rerank>synthesize"])
    assert nodes == ["graph", "rerank"] and loop_off is True
    assert _resolve_disabled(None, None) == ([], False)


def _graph_state(**kw):
    return {"question": "q", "area": "tax", "restrict": False, "disabled": [], "selected": [], "edges_off": [],
            "seeds": ["Section 194Z"], "vec_rank": [], "hop": 2, "loops": 0, "timings": {}, **kw}


def test_deselected_graph_edges_shrink_graph_traversal_results():
    from app.config import get_settings
    if not (get_settings().index_dir / "vectors.npy").exists():
        pytest.skip("index not built")
    from app.engines import n_graph
    from app.engines_common import get_index
    g = get_index().graph
    assert "Section 194Z" in g
    all_edges = [f"{u}|{d.get('relation', '')}|{v}" for u, v, d in g.edges(data=True)]
    full = n_graph(_graph_state())["graph_rank"]
    none = n_graph(_graph_state(edges_off=all_edges))["graph_rank"]
    own = set(get_index().by_id[c] for c in g.nodes["Section 194Z"]["chunks"])
    assert len(full) > len(none) and set(none) <= own   # without edges only the seed node's own chunks remain


def test_edge_into_fusion_switches_off_the_source_list():
    from app.engines import _resolve_disabled
    assert _resolve_disabled(None, ["bm25>fuse"]) == (["bm25"], False)
    assert _resolve_disabled(None, ["expand>vector"]) == (["vector"], False)


def test_workflow_topology_matches_langgraph_edges():
    from app.engines import WORKFLOW
    ids = {n["id"] for n in WORKFLOW["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in WORKFLOW["edges"])
    assert any(e.get("loop") for e in WORKFLOW["edges"])
    assert {"vector", "bm25"} <= {e["target"] for e in WORKFLOW["edges"] if e["source"] == "expand"}
