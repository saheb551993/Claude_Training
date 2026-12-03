"""Stage 1 - Normalization.

* NFKC / whitespace / dash normalization of document text (verbatim content is preserved:
  numbers, units and identifiers are never rewritten, so G4 numeric validation stays exact).
* Clinical synonym handling is NON-DESTRUCTIVE: the original text is kept for display and citation;
  synonym terms are exposed via SynonymMap.expand_terms() and appended to the *search text* in stage 3.
* A missing/invalid synonym map FAILS CLOSED (SynonymMapError): no index is built without it.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from healthrag.config import NormalizeConfig

SKIP_LINE_PREFIX = "> SYNTHETIC DOCUMENT"


class SynonymMapError(RuntimeError):
    pass


class CorpusIntegrityError(RuntimeError):
    pass


# ----------------------------------------------------------------------- synonyms
@dataclass(frozen=True)
class SynonymGroup:
    canonical: str
    terms: tuple[str, ...]  # canonical + synonyms, original spelling


def _term_regex(term: str) -> re.Pattern:
    case_sensitive = term.isupper() or (any(c.isdigit() for c in term) and term.upper() == term)
    flags = 0 if case_sensitive else re.IGNORECASE
    body = r"\s+".join(re.escape(part) for part in term.split())
    return re.compile(rf"(?<![A-Za-z0-9\-]){body}(?![A-Za-z0-9])(?!-[A-Za-z])", flags)


class SynonymMap:
    def __init__(self, groups: list[SynonymGroup], sha256: str, version: str):
        self.groups = groups
        self.sha256 = sha256
        self.version = version
        self._patterns = [[(t, _term_regex(t)) for t in g.terms] for g in groups]

    @classmethod
    def load(cls, path: Path) -> "SynonymMap":
        path = Path(path)
        if not path.is_file():
            raise SynonymMapError(f"synonym map missing: {path.as_posix()}")
        raw = path.read_bytes()
        try:
            data = yaml.safe_load(raw)
            groups = []
            for g in data["groups"]:
                canonical = str(g["canonical"]).strip()
                syns = [str(s).strip() for s in g["synonyms"] if str(s).strip()]
                if not canonical or not syns:
                    raise ValueError("empty canonical or synonyms")
                groups.append(SynonymGroup(canonical, tuple(dict.fromkeys([canonical, *syns]))))
        except Exception as exc:  # report precisely, never continue with a partial map
            raise SynonymMapError(f"synonym map invalid ({path.as_posix()}): {type(exc).__name__}") from exc
        if not groups:
            raise SynonymMapError(f"synonym map empty: {path.as_posix()}")
        return cls(groups, hashlib.sha256(raw).hexdigest(), str(data.get("version", "0")))

    def matched_groups(self, text: str) -> list[int]:
        return [i for i, pats in enumerate(self._patterns) if any(rx.search(text) for _, rx in pats)]

    def expand_terms(self, text: str) -> list[str]:
        """Terms of every group with a variant present in text, excluding terms already present.
        Deterministic order (group order, then term order)."""
        out: list[str] = []
        for i in self.matched_groups(text):
            for term, rx in self._patterns[i]:
                if not rx.search(text) and term not in out:
                    out.append(term)
        return out

    def expand_query(self, query: str) -> tuple[str, list[str]]:
        extra = self.expand_terms(query)
        return (f"{query} {' '.join(extra)}" if extra else query), extra


# ----------------------------------------------------------------------- text normalization
_DASHES = {"–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-"}


def normalize_text(text: str, cfg: NormalizeConfig) -> str:
    if cfg.nfkc:
        text = unicodedata.normalize("NFKC", text)
    for k, v in _DASHES.items():
        text = text.replace(k, v)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if cfg.collapse_whitespace:
        text = re.sub(r"[ \t ]+", " ", text)
        text = re.sub(r" *\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


# ----------------------------------------------------------------------- documents
@dataclass
class Document:
    doc_id: str
    doc_key: str  # doc_id@v<version>
    doc_type: str
    title: str
    version: str
    status: str
    effective_date: str
    product_codes: tuple[str, ...]
    lot: str
    path: str
    body: str  # normalized
    raw_sha256: str
    synthetic: bool = True
    meta: dict = field(default_factory=dict)


_FM = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.S)


def parse_document(path: Path, corpus_root: Path, cfg: NormalizeConfig) -> Document:
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    m = _FM.match(text.replace("\r\n", "\n"))
    if not m:
        raise CorpusIntegrityError(f"{path.name}: missing front matter")
    meta = yaml.safe_load(m.group(1))
    for k in ("doc_id", "doc_type", "title", "version", "status"):
        if k not in meta:
            raise CorpusIntegrityError(f"{path.name}: front matter missing '{k}'")
    version = str(meta["version"])
    return Document(
        doc_id=str(meta["doc_id"]),
        doc_key=f"{meta['doc_id']}@v{version}",
        doc_type=str(meta["doc_type"]),
        title=str(meta["title"]),
        version=version,
        status=str(meta["status"]),
        effective_date=str(meta.get("effective_date", "")),
        product_codes=tuple(meta.get("product_codes", [])),
        lot=str(meta.get("lot", "")),
        path=path.relative_to(corpus_root).as_posix(),
        body=normalize_text(m.group(2), cfg),
        raw_sha256=hashlib.sha256(raw).hexdigest(),
        synthetic=bool(meta.get("synthetic", False)),
        meta=meta,
    )


def verify_manifest(corpus_root: Path) -> list[str]:
    """Return a list of integrity problems (empty list = verified)."""
    mf = corpus_root / "manifest.json"
    if not mf.is_file():
        return ["manifest.json missing"]
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    problems = []
    on_disk = {p.relative_to(corpus_root).as_posix(): p for p in corpus_root.rglob("*.md")}
    for rel, digest in manifest["files"].items():
        p = on_disk.get(rel)
        if p is None:
            problems.append(f"missing file {rel}")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            problems.append(f"checksum mismatch {rel}")
    for rel in on_disk.keys() - manifest["files"].keys():
        problems.append(f"unlisted file {rel}")
    return problems


def corpus_hash(corpus_root: Path) -> str:
    return json.loads((corpus_root / "manifest.json").read_text(encoding="utf-8"))["corpus_hash"]


def load_corpus(corpus_root: Path, cfg: NormalizeConfig, verify: bool = True) -> list[Document]:
    corpus_root = Path(corpus_root)
    if verify:
        problems = verify_manifest(corpus_root)
        if problems:
            raise CorpusIntegrityError("; ".join(problems[:5]))
    docs = [parse_document(p, corpus_root, cfg) for p in sorted(corpus_root.rglob("*.md"))]
    keys = [d.doc_key for d in docs]
    if len(keys) != len(set(keys)):
        raise CorpusIntegrityError("duplicate doc_key (doc_id + version)")
    return docs
