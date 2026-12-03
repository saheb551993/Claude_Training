import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import pytest

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import generate_corpus  # noqa: E402
from app.ingest import ingest_corpus, ingest_file, validate_provenance  # noqa: E402
from app.ingest.loaders import load_file  # noqa: E402
from app.ingest.pipeline import infer_amendment_type, infer_effective_date  # noqa: E402


@pytest.fixture(scope="module")
def corpus_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("corpus")
    generate_corpus.main(out)
    return out


@pytest.fixture(scope="module")
def docs(corpus_dir):
    return ingest_corpus(corpus_dir)


def _text(docs, source_suffix, **loc):
    return "\n".join(
        d.page_content for d in docs
        if d.metadata["source_file"].endswith(source_suffix) and all(d.metadata.get(k) == v for k, v in loc.items())
    )


def test_manifest_lists_13_documents_across_three_areas(corpus_dir):
    manifest = json.loads((corpus_dir / "manifest.json").read_text())["documents"]
    assert len(manifest) == 13
    assert Counter(m["practice_area"] for m in manifest) == {"tax": 6, "grc": 4, "deals": 3}
    assert all(m["synthetic"] for m in manifest)


def test_all_formats_ingested(docs):
    assert {d.metadata["loader"] for d in docs} == {"pdf", "docx", "json", "csv"}
    assert len({d.metadata["source_file"] for d in docs}) == 13


def test_every_unit_has_full_provenance_and_no_none_values(docs):
    assert validate_provenance(docs) == []
    assert all(v is not None for d in docs for v in d.metadata.values())


def test_pdf_has_page_numbers_and_multi_page_pdf_splits(docs):
    kyc_pages = sorted(d.metadata["page"] for d in docs if d.metadata["source_file"].endswith("rbi_kyc_master_direction.pdf"))
    assert kyc_pages == [1, 2]


def test_pdf_table_text_survives(docs):
    assert "Every 2 years" in _text(docs, "rbi_kyc_master_direction.pdf")


def test_docx_split_by_clause_keeps_indemnity_clause_whole(docs):
    clause8 = _text(docs, "spa_project_falcon.docx", section="Clause 8. Indemnities")
    assert "8.1 General indemnity" in clause8 and "8.2 Specific Tax Indemnity" in clause8
    assert "INR 103.6 crore" in clause8
    assert "Clause 9" not in clause8


def test_docx_tables_rendered_as_rows(docs):
    notice = _text(docs, "notice_of_demand_zenith_2024.docx")
    assert "Total demand | | 68,67,000" in notice
    assert "Interest | Section 201Z: 1 percent per month for 18 months | 5,67,000" in notice


def test_json_rows_become_individual_documents(docs):
    rows = [d for d in docs if d.metadata["source_file"].endswith("tax_rates_table.json")]
    assert len(rows) == 11
    tr02 = next(d for d in rows if d.metadata["record_id"] == "TR-02")
    assert "threshold_inr: 1000000" in tr02.page_content and "None" not in tr02.page_content


def test_csv_rows_become_individual_documents(docs):
    rows = [d for d in docs if d.metadata["source_file"].endswith("grc_penalty_schedule.csv")]
    assert len(rows) == 7
    assert next(d for d in rows if d.metadata["record_id"] == "PS-03").metadata["row"] == 3


def test_effective_date_and_amendment_type_captured(docs):
    circular = next(d for d in docs if d.metadata["doc_id"] == "TAX-001")
    memo = next(d for d in docs if d.metadata["doc_id"] == "TAX-004")
    assert circular.metadata["amendment_type"] == "retrospective_clarification"
    assert memo.metadata["amendment_type"] == "prospective" and memo.metadata["effective_date"] == "2025-04-01"


def test_cross_document_anchor_entities_present(docs):
    assert "Nimbus Cloud Pte Ltd" in _text(docs, "notice_of_demand_zenith_2024.docx")
    assert "Nimbus Cloud Pte Ltd" in _text(docs, "valuation_report_zenith.pdf")
    assert "Varuna Auto Ltd" in _text(docs, "spa_project_falcon.docx")
    assert "Varuna Auto Ltd" in _text(docs, "valuation_report_zenith.pdf")
    assert "Income Tax Department" in _text(docs, "cbdt_circular_12_2024.pdf")


def test_notice_demand_arithmetic_is_consistent(docs):
    # 2% of 15.75 crore + 1%/month x 18 + 100% penalty
    tax = 0.02 * 15_75_00_000
    total = tax + tax * 0.18 + tax
    assert round(total) == 68_67_000
    assert "68,67,000" in _text(docs, "notice_of_demand_zenith_2024.docx")


def test_upload_without_manifest_infers_metadata(tmp_path):
    f = tmp_path / "new_circular.json"
    f.write_text(json.dumps({"records": [{"record_id": "X-1", "note": "x"}]}))
    out = ingest_file(f, practice_area="tax")
    assert out[0].metadata["doc_id"].startswith("UP-")
    assert out[0].metadata["practice_area"] == "tax" and out[0].metadata["synthetic"] is False
    assert validate_provenance(out) == []


def test_invalid_practice_area_rejected(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        ingest_file(f, practice_area="marketing")


def test_unsupported_extension_rejected(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("hi")
    with pytest.raises(ValueError, match="Unsupported"):
        load_file(f)


def test_inference_helpers():
    assert infer_effective_date("This takes effect from 1 April 2025 and applies") == "2025-04-01"
    assert infer_effective_date("no dates here") == ""
    assert infer_amendment_type("a retrospective clarification") == "retrospective_clarification"
    assert infer_amendment_type("applies prospectively") == "prospective"
    assert infer_amendment_type("a plain notice with no timing language") == "unknown"
