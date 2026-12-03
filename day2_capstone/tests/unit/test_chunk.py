import re

from healthrag.config import ChunkConfig
from healthrag.stages.chunk import chunk_document, count_tokens, naive_fixed_chunks


def by_key(docs):
    return {d.doc_key: d for d in docs}


def test_dosing_table_is_atomic_but_naive_chunking_splits_it(docs, chunked):
    chunks, _ = chunked
    table_rows = ["| VX-200 150 mg |", "| VX-200 300 mg |", "| Placebo |", "| Rescue (VX-200 300 mg) |"]
    holders = [c for c in chunks if c.doc_key == "PRT-VX200-P3-001@v1.0" and "| Arm |" in c.text]
    assert len(holders) == 1 and holders[0].kind == "table"
    assert all(r in holders[0].text for r in table_rows)
    # baseline: fixed-size chunking over the raw body tears the same table apart
    body = by_key(docs)["PRT-VX200-P3-001@v1.0"].body
    naive = naive_fixed_chunks(body, 350)
    assert not any(all(r in n for r in table_rows) for n in naive)


def test_exclusion_criteria_list_is_one_chunk(chunked):
    chunks, _ = chunked
    holders = [c for c in chunks if c.doc_key == "PRT-VX200-P3-001@v1.0" and "Pregnancy, breastfeeding" in c.text]
    assert len(holders) == 1 and holders[0].kind == "list"
    assert "8. Known hypersensitivity" in holders[0].text and "1. Pregnancy" in holders[0].text


def test_all_tolerance_tables_atomic(chunked):
    chunks, _ = chunked
    spec = [c for c in chunks if c.doc_key == "BR-VX200-DS-017@v1.0" and "| Test | Unit | Specification |" in c.text]
    assert len(spec) == 1 and spec[0].text.count("\n|") >= 7  # header + sep + 6 params


def test_prose_overlap_is_exact_and_within_10_to_15_percent(docs, cfg):
    d = by_key(docs)["PRT-VX200-P3-001@v1.0"]
    chunks, _ = chunk_document(d, cfg.chunk)
    prose = [c for c in chunks if c.kind == "prose" and c.section.startswith("1. Study Overview")]
    assert len(prose) >= 2, "preamble must exceed one window so overlap is exercised"
    overlap = round(cfg.chunk.size_tokens * cfg.chunk.overlap_pct / 100)
    assert 0.10 <= overlap / cfg.chunk.size_tokens <= 0.15
    for prev, cur in zip(prose, prose[1:]):
        assert cur.overlap_prev_tokens == overlap
        tail = re.findall(r"\w+|[^\w\s]", prev.text)[-overlap:]
        head = re.findall(r"\w+|[^\w\s]", cur.text)[:overlap]
        assert tail == head, "overlap region must be identical text"
    assert all(c.token_count <= cfg.chunk.max_chunk_tokens for c in prose)


def test_oversize_table_becomes_row_groups_with_repeated_header_and_full_parent(chunked, cfg):
    chunks, parents = chunked
    rows = [c for c in chunks if c.kind == "table_rows"]
    assert len(rows) >= 2
    table_ids = {c.table_id for c in rows}
    assert len(table_ids) == 1
    for c in rows:
        assert c.text.startswith("| Section | Content | Module group | Requirement |")
        assert c.token_count <= cfg.chunk.max_chunk_tokens
    parent = parents[table_ids.pop()]
    assert parent.kind == "table" and parent.text.count("\n| ") >= 60
    covered = sum(c.text.count("\n| ") for c in rows)  # data rows only (separator '|---' does not match)
    assert covered == 60, "every row appears in exactly one row-group chunk"


def test_no_chunk_exceeds_the_embedder_cap(chunked, cfg):
    chunks, _ = chunked
    assert max(c.token_count for c in chunks) <= cfg.chunk.max_chunk_tokens


def test_chunk_ids_deterministic_and_unique(docs, cfg):
    a = [c.chunk_id for d in docs for c in chunk_document(d, cfg.chunk)[0]]
    b = [c.chunk_id for d in docs for c in chunk_document(d, cfg.chunk)[0]]
    assert a == b and len(a) == len(set(a))
    assert a[0] == "BR-CR150-DS-003@v1.0#000"


def test_every_chunk_has_a_parent_and_metadata(chunked):
    chunks, parents = chunked
    for c in chunks:
        assert c.parent_id in parents
        assert c.doc_id and c.doc_type and c.version and c.status in {"effective", "superseded"}
    assert any(c.status == "superseded" for c in chunks)


def test_synthetic_banner_is_not_indexed(chunked):
    chunks, _ = chunked
    assert not any("SYNTHETIC DOCUMENT" in c.text for c in chunks)


def test_small_chunk_size_still_respects_invariants(docs):
    cfg = ChunkConfig(size_tokens=60, overlap_pct=15.0, max_chunk_tokens=120)
    d = by_key(docs)["PRT-VX200-P3-001@v1.0"]
    chunks, _ = chunk_document(d, cfg)
    prose = [c for c in chunks if c.kind == "prose"]
    assert any(c.overlap_prev_tokens == round(60 * 0.15) for c in prose)
    assert all(c.token_count <= 120 for c in chunks if c.kind == "prose")
    assert count_tokens("a b") == 2
