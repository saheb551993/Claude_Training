from app.config import EngineName, PracticeArea, Settings


def test_hyperparameter_defaults_match_spec():
    h = Settings().hyper
    assert (h.chunk_size, h.chunk_overlap) == (600, 60)
    assert h.hyde_passages == 3
    assert h.hop_radius == 2
    assert h.rrf_k == 60


def test_embedding_model_is_bge_m3_1024d():
    s = Settings()
    assert s.embedding_model == "BAAI/bge-m3"
    assert s.embedding_dim == 1024


def test_enums_cover_three_areas_and_engines():
    assert {a.value for a in PracticeArea} == {"tax", "grc", "deals"}
    assert {e.value for e in EngineName} == {"standard", "hyde", "graph"}


def test_api_key_is_secret_and_not_in_repr():
    s = Settings()
    assert "sk-or-" not in repr(s)
