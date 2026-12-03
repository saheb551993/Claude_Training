from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus" / "synthetic"
SYNONYMS = ROOT / "data" / "synonyms" / "clinical_synonyms.yaml"


@pytest.fixture(scope="session")
def cfg():
    from healthrag.config import default_config

    return default_config()


@pytest.fixture(scope="session")
def docs(cfg):
    from healthrag.stages.normalize import load_corpus

    return load_corpus(CORPUS, cfg.normalize)


@pytest.fixture(scope="session")
def synonyms():
    from healthrag.stages.normalize import SynonymMap

    return SynonymMap.load(SYNONYMS)


@pytest.fixture(scope="session")
def chunked(docs, cfg):
    from healthrag.stages.chunk import chunk_corpus

    return chunk_corpus(docs, cfg.chunk)


@pytest.fixture(scope="session")
def built(cfg, tmp_path_factory):
    """Index built once with the deterministic test embedder (fast)."""
    from healthrag.pipeline import build_offline
    from healthrag.stages.embed import HashingEmbedder

    out = tmp_path_factory.mktemp("idx")
    bundle, trace = build_offline(cfg, CORPUS, SYNONYMS, out, embedder=HashingEmbedder(256))
    return bundle, trace, out
