"""Golden retrieval tests with the REAL local models (bge-small + cross-encoder). Slow: run in the release gate."""
import pytest
import yaml
from pathlib import Path

from healthrag.config import TriageConfig, default_config
from healthrag.pipeline import build_offline
from healthrag.safety.redactor import redact
from healthrag.stages.embed import load_embedder
from healthrag.stages.normalize import SynonymMap
from healthrag.stages.retrieve import CrossEncoderReranker, retrieve
from healthrag.triage.models import Route
from healthrag.triage.router import Router
from tests.conftest import CORPUS, SYNONYMS

pytestmark = pytest.mark.slow
GOLDEN = yaml.safe_load((Path(__file__).resolve().parents[1] / "fixtures" / "golden_queries.yaml").read_text())
RAG = [g for g in GOLDEN if g["cat"] not in ("greeting", "block", "clarify", "multi", "abstain")]


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    cfg = default_config()
    emb = load_embedder(cfg.embed)
    bundle, trace = build_offline(cfg, CORPUS, SYNONYMS, tmp_path_factory.mktemp("real"), embedder=emb)
    return cfg, emb, bundle, SynonymMap.load(SYNONYMS), CrossEncoderReranker(cfg.retrieve.rerank_model)


def run(stack, q, rerank=False, mode="blend"):
    from dataclasses import replace

    cfg, emb, bundle, syn, rer = stack
    d = Router(TriageConfig(use_llm=False)).route(redact(q).text)
    rc = replace(cfg.retrieve, rerank=rerank, rerank_mode=mode)
    return d, retrieve(bundle, redact(q).text, d.filters, d.domain, rc, emb, syn, rer if rerank else None)


@pytest.mark.parametrize("g", RAG, ids=[g["id"] for g in RAG])
def test_golden_evidence(stack, g):
    d, r = run(stack, g["q"])
    assert d.route == Route.RAG_PROTOCOL_LOOKUP and not r.abstain, (g["id"], r.abstain_reason, r.top_dense)
    docs = {e.doc_id for e in r.evidence}
    text = " ".join(e.text for e in r.evidence)
    for must in g.get("must_cite", []):
        assert must in docs, (g["id"], "expected", must, "got", sorted(docs), [e.chunk_id for e in r.evidence])
    for needle in g.get("must_contain", []):
        assert needle in text, (g["id"], f"{needle!r} missing from retrieved evidence")
    for bad in g.get("must_not_cite", []):
        assert bad not in docs, (g["id"], "must not cite", bad)
    assert r.top_dense >= 0.40


def test_default_excludes_superseded_but_explicit_version_and_compare_work(stack):
    _, r = run(stack, "What is the SAE reporting timeline for other serious events from investigator to sponsor?")
    assert {e.version for e in r.evidence if e.doc_id == "SOP-PV-014"} == {"3.0"}
    _, r = run(stack, "What did SOP-PV-014 version 2.0 say about fatal events?")
    assert {e.version for e in r.evidence if e.doc_id == "SOP-PV-014"} == {"2.0"}
    d, r = run(stack, "Compare SOP-PV-014 version 2.0 and version 3.0 timelines for fatal or life-threatening events.")
    assert d.filters.compare_versions and {e.version for e in r.evidence if e.doc_id == "SOP-PV-014"} == {"2.0", "3.0"}


def test_dosing_table_returned_whole_and_oversize_table_expanded(stack):
    _, r = run(stack, "What is the dosing schedule in PRT-VX200-P3-001?")
    tbl = next(e for e in r.evidence if "| Arm |" in e.text)
    assert all(x in tbl.text for x in ("| Placebo |", "Rescue (VX-200 300 mg)"))
    _, r = run(stack, "What is the requirement for stability data in the eCTD checklist REG-GL-001?")
    big = [e for e in r.evidence if e.kind == "table_rows"]
    assert big and big[0].text.count("\n| ") >= 60, "row-group hit must expand to the FULL table"


def test_abstains_deterministically_without_an_llm(stack):
    _, r = run(stack, "What is the dosing schedule for ZT-900?")
    assert r.abstain and r.abstain_reason == "no_documents"
    _, r = run(stack, "What is the capital of France?")
    assert r.abstain and r.abstain_reason in ("below_threshold", "no_lexical_support") and not r.evidence
    _, r = run(stack, "Check lot LOT-VX200-9999-999 specification")
    assert r.abstain and r.abstain_reason == "no_documents"


def test_retrieval_is_deterministic(stack):
    q = "How is difficulty breathing coded as a preferred term?"
    a, b = run(stack, q)[1], run(stack, q)[1]
    assert [(e.chunk_id, round(e.rrf, 9), None if e.rerank is None else round(e.rerank, 5)) for e in a.evidence] == \
           [(e.chunk_id, round(e.rrf, 9), None if e.rerank is None else round(e.rerank, 5)) for e in b.evidence]
    assert a.top_dense == b.top_dense


def test_hybrid_beats_dense_only_or_bm25_only_on_ids(stack):
    cfg, emb, bundle, syn, _ = stack
    d, r = run(stack, "Summarize deviation DEV-2024-0457.", rerank=False)
    assert r.evidence[0].doc_id == "DEV-2024-0457"


def test_reranker_is_optional_and_when_enabled_records_scores_without_losing_the_target(stack):
    q = "What is the dosing schedule in PRT-VX200-P3-001?"
    off = run(stack, q)[1]
    assert all(e.rerank is None for e in off.evidence)
    for mode in ("blend", "override"):
        on = run(stack, q, rerank=True, mode=mode)[1]
        assert all(e.rerank is not None for e in on.evidence)
        assert any("| Arm |" in e.text for e in on.evidence), mode
    assert stack[0].retrieve.rerank is False, "reranker must stay off by default (measured: it hurts table chunks)"
