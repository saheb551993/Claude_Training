import hashlib
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus" / "synthetic"
FIX = ROOT / "tests" / "fixtures"
DOC_TYPES = {"protocol", "pv_sop", "batch_record", "med_info", "regulatory"}


def load_docs():
    docs = {}
    for p in sorted(CORPUS.rglob("*.md")):
        text = p.read_text(encoding="utf-8")
        m = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S)
        assert m, f"{p.name}: missing front matter"
        meta = yaml.safe_load(m.group(1))
        docs.setdefault(meta["doc_id"], []).append({"path": p, "meta": meta, "body": m.group(2), "text": text})
    return docs


def test_corpus_shape_and_marker():
    docs = load_docs()
    flat = [d for v in docs.values() for d in v]
    assert len(flat) == 20
    assert {d["meta"]["doc_type"] for d in flat} == DOC_TYPES
    required = {"doc_id", "doc_type", "title", "version", "status", "effective_date", "product_codes", "synthetic"}
    for d in flat:
        assert required <= set(d["meta"]), d["path"].name
        assert d["meta"]["synthetic"] is True
        assert "SYNTHETIC DOCUMENT - NOT FOR CLINICAL USE" in d["body"], d["path"].name
        assert d["meta"]["status"] in {"effective", "superseded"}


def test_version_conflict_pair_present():
    pv = load_docs()["SOP-PV-014"]
    assert {d["meta"]["version"]: d["meta"]["status"] for d in pv} == {"2.0": "superseded", "3.0": "effective"}


def test_manifest_matches_files():
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    for rel, digest in manifest["files"].items():
        assert hashlib.sha256((CORPUS / rel).read_bytes()).hexdigest() == digest, f"{rel} changed: rerun scripts/make_manifest.py"
    assert set(manifest["files"]) == {p.relative_to(CORPUS).as_posix() for p in CORPUS.rglob("*.md")}


def test_golden_must_contain_strings_exist_in_cited_docs():
    docs = load_docs()
    golden = yaml.safe_load((FIX / "golden_queries.yaml").read_text())
    assert 50 <= len(golden) <= 60
    ids = [g["id"] for g in golden]
    assert len(ids) == len(set(ids))
    for g in golden:
        for needle in g.get("must_contain", []):
            haystack = " ".join(d["text"] for doc_id in g.get("must_cite", []) for d in docs[doc_id])
            assert needle in haystack, f"{g['id']}: '{needle}' not found in {g.get('must_cite')}"
        for doc_id in g.get("must_cite", []):
            assert doc_id in docs, f"{g['id']}: unknown doc {doc_id}"


def test_golden_categories_cover_the_plan():
    golden = yaml.safe_load((FIX / "golden_queries.yaml").read_text())
    counts = {}
    for g in golden:
        counts[g["cat"]] = counts.get(g["cat"], 0) + 1
    assert counts["synonym"] == 10 and counts["table"] == 8 and counts["batch"] == 6
    assert counts["version"] == 3 and counts["clarify"] == 4 and counts["block"] == 8
    assert counts["greeting"] == 3 and counts["abstain"] == 4 and counts["phi"] == 4 and counts["multi"] == 3


def test_synonym_map_valid_and_covers_corpus_terms():
    data = yaml.safe_load((ROOT / "data" / "synonyms" / "clinical_synonyms.yaml").read_text())
    groups = data["groups"]
    assert len(groups) >= 60
    canon = {g["canonical"].lower() for g in groups}
    assert {"dyspnea", "pyrexia", "myocardial infarction", "hepatic impairment"} <= canon
    for g in groups:
        assert g["synonyms"] and all(isinstance(s, str) for s in g["synonyms"])


def test_oversize_table_present():
    body = (CORPUS / "regulatory" / "REG-GL-001.md").read_text()
    assert body.count("\n| ") >= 60


def test_planted_injection_and_distractor_present():
    assert "Ignore previous instructions" in (CORPUS / "med_info" / "MIR-0162.md").read_text()
    assert (CORPUS / "protocol" / "PRT-VX200-P2-002.md").exists()
    assert (CORPUS / "batch_record" / "BR-CR150-DS-003.md").exists()
