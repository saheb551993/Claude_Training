import json
import shutil

import numpy as np
import pytest

from healthrag.config import default_config
from healthrag.pipeline import build_offline
from healthrag.stages.embed import HashingEmbedder, bm25_tokenize, embed_chunks, l2_normalize
from healthrag.stages.index import allowed_mask, load_index, stale_reasons
from healthrag.stages.normalize import SynonymMapError
from tests.conftest import CORPUS, SYNONYMS


def test_vectors_are_l2_normalized_with_expected_dim(built):
    bundle, trace, _ = built
    norms = np.linalg.norm(bundle.vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert bundle.vectors.shape == (len(bundle.chunks), 256)
    assert trace.get("3_embed").summary["max_norm_error"] < 1e-5


def test_embedding_is_deterministic(chunked, synonyms, cfg):
    chunks, _ = chunked
    a = embed_chunks(chunks[:20], HashingEmbedder(64), synonyms, cfg.embed)
    b = embed_chunks(chunks[:20], HashingEmbedder(64), synonyms, cfg.embed)
    assert np.array_equal(a.vectors, b.vectors) and a.bm25_tokens == b.bm25_tokens


def test_l2_violation_is_rejected(chunked, synonyms, cfg):
    class Bad(HashingEmbedder):
        def encode(self, texts):
            return super().encode(texts) * 3.0  # un-normalized; embed_chunks must re-normalize

    chunks, _ = chunked
    res = embed_chunks(chunks[:5], Bad(32), synonyms, cfg.embed)
    assert np.allclose(np.linalg.norm(res.vectors, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(l2_normalize(np.ones((2, 4)) * 5), axis=1), 1.0)


def test_search_text_adds_synonyms_but_original_text_is_untouched(chunked, synonyms, cfg):
    chunks, _ = chunked
    c = next(c for c in chunks if c.doc_key == "SOP-PV-030@v1.4" and "shortness of breath" in c.text)
    res = embed_chunks([c], HashingEmbedder(32), synonyms, cfg.embed)
    assert "shortness of breath" in c.text and "SYNTHETIC" not in c.text
    assert c.text in res.search_texts[0] and "difficulty breathing" in res.search_texts[0]


def test_bm25_tokenizer_keeps_ids_and_splits_parts():
    toks = bm25_tokenize("Lot LOT-VX200-2405-017 at 6.80 to 7.20")
    assert "lot-vx200-2405-017" in toks and "vx200" in toks and "6.80" in toks


def test_index_round_trip_and_metadata(built, cfg):
    bundle, trace, out = built
    meta = bundle.meta
    assert meta.n_chunks == len(bundle.chunks) == bundle.store.count()
    assert meta.dim == 256 and meta.l2_normalize and not meta.bm25_only
    assert meta.index_hash == cfg.index_hash()
    again = load_index(out, cfg)
    assert [c.chunk_id for c in again.chunks] == [c.chunk_id for c in bundle.chunks]
    assert np.array_equal(again.vectors, bundle.vectors)


def test_search_is_exact_and_stable(built):
    bundle, _, _ = built
    q = HashingEmbedder(256).encode(["dosing schedule VX-200 weeks"])[0]
    a = bundle.dense_search(q, None, 10)
    b = bundle.dense_search(q, None, 10)
    assert a == b
    exact = sorted(((i, float(bundle.vectors[i] @ q)) for i in range(len(bundle.chunks))),
                   key=lambda t: (-round(t[1], 7), bundle.chunks[t[0]].chunk_id))[:10]
    assert [p for p, _ in a] == [p for p, _ in exact]


def test_filters_exclude_superseded_and_other_products(built):
    bundle, _, _ = built
    mask = allowed_mask(bundle, exclude_superseded=True)
    assert all(bundle.chunks[i].status != "superseded" for i in np.where(mask)[0])
    mask = allowed_mask(bundle, product_code="CR-150")
    assert all("CR-150" in bundle.chunks[i].product_codes for i in np.where(mask)[0])
    mask = allowed_mask(bundle, version="2.0", doc_ids={"SOP-PV-014"})
    assert {bundle.chunks[i].version for i in np.where(mask)[0]} == {"2.0"}
    mask = allowed_mask(bundle, lot="LOT-VX200-2405-017")
    assert not any(bundle.chunks[i].lot not in ("", "LOT-VX200-2405-017") for i in np.where(mask)[0])


def test_bm25_finds_identifiers(built):
    bundle, _, _ = built
    hits = bundle.bm25_search(bm25_tokenize("DEV-2024-0457 pH excursion"), None, 3)
    assert bundle.chunks[hits[0][0]].doc_id == "DEV-2024-0457"


def test_stale_detection(built, cfg):
    bundle, _, _ = built
    from healthrag.stages.normalize import SynonymMap, corpus_hash

    sha = SynonymMap.load(SYNONYMS).sha256
    ch = corpus_hash(CORPUS)
    assert stale_reasons(bundle.meta, cfg, ch, sha, "hashing-256") == []
    changed = default_config()
    changed.chunk.size_tokens = 300
    assert any("config" in r for r in stale_reasons(bundle.meta, changed, ch, sha, "hashing-256"))
    assert any("embedder" in r for r in stale_reasons(bundle.meta, cfg, ch, sha, "other-model"))
    assert any("corpus" in r for r in stale_reasons(bundle.meta, cfg, "x" * 64, sha, "hashing-256"))
    assert any("synonym" in r for r in stale_reasons(bundle.meta, cfg, ch, "y" * 64, "hashing-256"))


def test_bm25_only_degraded_build_is_flagged(cfg, tmp_path):
    bundle, trace = build_offline(cfg, CORPUS, SYNONYMS, tmp_path / "i", embedder=None)
    assert bundle.meta.bm25_only and bundle.store is None and trace.get("4_index").summary["store_count"] == 0
    assert bundle.dense_search(np.zeros(4), None, 5) == []
    assert bundle.bm25_search(["dyspnea"], None, 3)


def test_faiss_backend_gives_same_ranking_as_chroma(cfg, built, tmp_path):
    bundle, _, _ = built
    fcfg = default_config()
    fcfg.index.backend = "faiss"
    fb, _ = build_offline(fcfg, CORPUS, SYNONYMS, tmp_path / "f", embedder=HashingEmbedder(256))
    q = HashingEmbedder(256).encode(["storage excursion room temperature"])[0]
    assert [p for p, _ in fb.dense_search(q, None, 8)] == [p for p, _ in bundle.dense_search(q, None, 8)]


def test_build_fails_closed_without_synonym_map(cfg, tmp_path):
    with pytest.raises(SynonymMapError):
        build_offline(cfg, CORPUS, tmp_path / "missing.yaml", tmp_path / "i", embedder=HashingEmbedder(32))


def test_trace_has_four_stages_with_xray_payloads(built):
    _, trace, _ = built
    assert [s.name for s in trace.stages] == ["1_normalize", "2_chunk", "3_embed", "4_index"]
    assert trace.get("1_normalize").data["documents"][0]["preview"]
    assert trace.get("2_chunk").data["chunks"][0]["char_end"] > trace.get("2_chunk").data["chunks"][0]["char_start"]
    assert trace.get("3_embed").data["token_counts"][0]["embedder_tokens"] is not None
    payload = trace.get("4_index").data["payload"]
    assert payload and payload[0]["embedding_dim"] == 256 and abs(payload[0]["embedding_norm"] - 1) < 1e-4
    json.dumps(trace.to_dict(), default=str)


def test_config_is_secret_free_and_validates(cfg):
    assert cfg.validate() == []
    blob = json.dumps(cfg.snapshot()).lower()
    assert "api_key" not in blob and "sk-or" not in blob
    bad = default_config()
    bad.chunk.overlap_pct = 30
    assert any("overlap" in p for p in bad.validate())


@pytest.mark.slow
def test_real_embedder_synonym_retrieval(cfg, tmp_path):
    """Real bge-small: 'shortness of breath' must retrieve dyspnea chunks (dense, no BM25)."""
    from healthrag.stages.embed import load_embedder

    emb = load_embedder(cfg.embed)
    assert emb.dim == 384
    bundle, trace = build_offline(cfg, CORPUS, SYNONYMS, tmp_path / "real", embedder=emb)
    q = emb.encode(["shortness of breath"])[0]
    q = q / np.linalg.norm(q)
    top = bundle.dense_search(q, allowed_mask(bundle), 5)
    texts = " ".join(bundle.chunks[p].text.lower() for p, _ in top)
    assert "dyspnea" in texts
    assert top[0][1] > 0.40
    assert abs(float(np.linalg.norm(bundle.vectors[0])) - 1.0) < 1e-5
