import shutil

import pytest

from healthrag.config import NormalizeConfig
from healthrag.stages.normalize import (CorpusIntegrityError, SynonymMap, SynonymMapError, load_corpus,
                                        normalize_text, verify_manifest)
from tests.conftest import CORPUS, SYNONYMS


def test_normalize_text_unicode_whitespace_dashes():
    out = normalize_text("Dose  of\t150 mg –  m²\r\n\r\n\r\n\r\nnext   ", NormalizeConfig())
    assert out == "Dose of 150 mg - m2\n\nnext\n"


def test_numbers_units_and_ids_survive_normalization(docs):
    d = {x.doc_key: x for x in docs}["BR-VX200-DS-017@v1.0"]
    for must in ("6.80 to 7.20", "LOT-VX200-2405-017", "mOsm/kg", "less than 0.5"):
        assert must in d.body


def test_corpus_loads_20_docs_with_versions(docs):
    assert len(docs) == 20
    keys = {d.doc_key for d in docs}
    assert {"SOP-PV-014@v2.0", "SOP-PV-014@v3.0"} <= keys


def test_synonym_expansion_both_directions(synonyms):
    assert "dyspnea" in synonyms.expand_terms("The patient reported shortness of breath")
    assert "shortness of breath" in synonyms.expand_terms("Dyspnea of Grade 3")
    assert "heart attack" in synonyms.expand_terms("history of myocardial infarction")
    assert "liver problems" in synonyms.expand_terms("Hepatic impairment (Child-Pugh class B)")


def test_abbreviations_are_case_sensitive_and_hyphen_safe(synonyms):
    assert "myocardial infarction" in synonyms.expand_terms("prior MI documented")
    assert "myocardial infarction" not in synonyms.expand_terms("the mi value was low")
    # 'Child' inside 'Child-Pugh' must NOT trigger the pediatric group
    assert "pediatric" not in synonyms.expand_terms("Hepatic impairment (Child-Pugh class B or C)")
    assert "pediatric" in synonyms.expand_terms("studied in children")


def test_expand_query_reports_added_terms(synonyms):
    q, extra = synonyms.expand_query("fever after dosing")
    assert "pyrexia" in extra and q.startswith("fever after dosing")


def test_missing_synonym_map_fails_closed(tmp_path):
    with pytest.raises(SynonymMapError, match="missing"):
        SynonymMap.load(tmp_path / "nope.yaml")


def test_invalid_synonym_map_fails_closed(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("groups:\n  - {canonical: x}\n")
    with pytest.raises(SynonymMapError, match="invalid"):
        SynonymMap.load(bad)
    empty = tmp_path / "empty.yaml"
    empty.write_text("groups: []\n")
    with pytest.raises(SynonymMapError):
        SynonymMap.load(empty)


def test_manifest_verified_and_tampering_blocks_load(tmp_path):
    assert verify_manifest(CORPUS) == []
    copy = tmp_path / "corpus"
    shutil.copytree(CORPUS, copy)
    target = next(copy.rglob("MIR-0178.md"))
    target.write_text(target.read_text().replace("14 days", "21 days"))
    assert any("checksum mismatch" in p for p in verify_manifest(copy))
    with pytest.raises(CorpusIntegrityError):
        load_corpus(copy, NormalizeConfig())
