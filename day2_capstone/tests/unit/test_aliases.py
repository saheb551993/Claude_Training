import yaml

from tests.conftest import ROOT
from tests.unit.test_corpus_fixtures import load_docs


def test_every_corpus_product_has_an_alias_entry():
    aliases = yaml.safe_load((ROOT / "data" / "synonyms" / "products.yaml").read_text())["products"]
    corpus_products = {p for versions in load_docs().values() for d in versions for p in d["meta"]["product_codes"]}
    assert corpus_products <= set(aliases), corpus_products - set(aliases)
    assert all(v["names"] for v in aliases.values())
