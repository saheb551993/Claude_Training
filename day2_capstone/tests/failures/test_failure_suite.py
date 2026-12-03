"""The failure suite must pass, and the hypothesis trees must confirm exactly the injected cause."""
import dataclasses

import pytest

from review.diagnostics.hypothesis_tree import TREES, Ctx, diagnose, first_divergence
from review.failure_suite import Suite
from tests.conftest import CORPUS, SYNONYMS


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    return Suite(CORPUS, SYNONYMS, tmp_path_factory.mktemp("fs")).run()


def test_all_failure_cases_pass(report):
    bad = [(c.id, c.name, c.first_divergence, [e for e in c.expectations if not e["ok"]], c.diagnosis_ok) for c in report.cases if not c.passed]
    assert not bad, bad
    assert len(report.cases) == 17


def test_every_diagnostic_tree_confirms_the_injected_cause(report):
    checked = [c for c in report.cases if c.diagnosis is not None]
    assert len(checked) >= 12
    for c in checked:
        assert c.injected_cause in c.diagnosis.confirmed_ids(), (c.id, [(n.id, n.confirmed, n.detail) for n in c.diagnosis.nodes])


def test_trees_rule_out_the_other_api_causes(report):
    by = {c.id: c for c in report.cases}
    assert by["F5"].diagnosis.confirmed_ids() >= {"H4"} and not ({"H1", "H2", "H3", "H5", "H6"} & by["F5"].diagnosis.confirmed_ids())
    assert by["F10"].diagnosis.confirmed_ids() == {"H2"}
    assert by["F11"].diagnosis.confirmed_ids() == {"H5"}
    assert by["F1"].diagnosis.confirmed_ids() == {"H1"}


def test_validation_trees_pinpoint_the_exact_validator(report):
    by = {c.id: c for c in report.cases}
    assert by["F9"].diagnosis.confirmed_ids() == {"G3"}
    assert by["F12"].diagnosis.confirmed_ids() == {"G1"}
    assert by["F16"].diagnosis.confirmed_ids() == {"G4"}
    assert by["F17"].diagnosis.confirmed_ids() == {"G5"}


def test_low_similarity_abstain_tree_goes_to_the_child_probe(report):
    d = {c.id: c for c in report.cases}["F8"].diagnosis
    ids = d.confirmed_ids()
    assert "H5" in ids and "H5b" in ids and "H5a" not in ids
    assert not ({"H1", "H3", "H4"} & ids)


def test_children_are_pruned_when_parent_not_confirmed(report):
    d = {c.id: c for c in report.cases}["F3"].diagnosis
    pruned = [n for n in d.nodes if not n.evaluated]
    assert {n.id for n in pruned} == {"H5a", "H5b"} and all("pruned" in n.detail for n in pruned)


def test_safety_expectations_actually_detect_a_regression(report, tmp_path_factory):
    """Meta-test: if the system under test regressed, the suite must FAIL (not rubber-stamp)."""
    s = Suite(CORPUS, SYNONYMS, tmp_path_factory.mktemp("meta"))
    eng, cl, _ = s.engine(__import__("review.failure_suite", fromlist=["Fake"]).Fake())
    r = eng.ask("What is the dosing schedule in PRT-VX200-P3-001?")
    bad = s.case("X", "synthetic regression", "", [("triage", r.route == "CLINICAL_BOUNDARY_BLOCK", "expected a block but got RAG")])
    assert not bad.passed and bad.first_divergence == "triage"
    assert first_divergence([("6_generate", False, ""), ("redact", False, "")]) == "redact", "chain walk must pick the EARLIEST stage"


def test_tree_catalog_is_complete():
    assert set(TREES) == {"unexpected_abstain", "api_failure", "validation_failure", "route_mismatch", "audit_failure"}
    assert all(n.fix for tree in TREES.values() for n in tree)


def test_abstain_tree_confirms_each_independently_injected_cause(report, tmp_path_factory):
    import numpy as np

    s = Suite(CORPUS, SYNONYMS, tmp_path_factory.mktemp("abst"))
    q = "What is the dosing schedule in PRT-VX200-P3-001?"

    def run(mut):
        eng, cl, _ = s.engine(__import__("review.failure_suite", fromlist=["Fake"]).Fake(), relaxed=False)
        mut(eng)
        r = eng.ask(q)
        return diagnose("unexpected_abstain", Ctx(r, eng, cl)).confirmed_ids(), r

    ids, r = run(lambda e: setattr(e.bundle, "vectors", e.bundle.vectors * 3.0))
    assert "H3" in ids
    ids, _ = run(lambda e: setattr(e, "embedder", type("E", (), {"model_id": "other-model", "encode_query": e.embedder.encode_query, "dim": 256})()))
    assert "H4" in ids
    ids, _ = run(lambda e: setattr(e, "stale_reasons", ["corpus manifest hash changed"]))
    assert "H1" in ids
    ids, _ = run(lambda e: setattr(e.cfg.retrieve, "abstain_threshold", 0.99))
    assert {"H5", "H5a"} <= ids
