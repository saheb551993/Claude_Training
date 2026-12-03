"""Structure-aware parent/child chunking with exact token counts from the embedder tokenizer."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .config import Params
from .loaders import Block, ParsedDoc

_ABBREV = {"dr", "mr", "mrs", "ms", "vs", "fig", "no", "approx", "e.g", "i.e", "etc", "al",
           "mg", "ml", "i.v", "p.o", "q.d", "b.i.d", "t.i.d", "st", "inc", "ref"}
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


class TokenCounter:
    """Counts tokens with the embedding model's own WordPiece tokenizer (no truncation)."""

    def __init__(self, hf_tokenizer=None):
        self._tok = None
        if hf_tokenizer is not None:
            from tokenizers import Tokenizer

            self._tok = Tokenizer.from_str(hf_tokenizer.to_str())  # private copy
            self._tok.no_truncation()
            self._tok.no_padding()

    def count_many(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        if self._tok is None:  # fallback approximation
            return [max(1, int(len(t.split()) * 1.4)) for t in texts]
        return [len(e.ids) for e in self._tok.encode_batch(texts, add_special_tokens=False)]


def split_sentences(text: str) -> list[str]:
    parts = _SENT_SPLIT.split(text)
    merged: list[str] = []
    for part in parts:
        if merged:
            last_word = merged[-1].rstrip(".").split()[-1].lower().strip("(") if merged[-1].split() else ""
            if last_word in _ABBREV:
                merged[-1] += " " + part
                continue
        merged.append(part)
    return [m.strip() for m in merged if m.strip()]


@dataclass
class Unit:
    text: str
    page: int | None
    tokens: int
    new_para: bool


@dataclass
class Parent:
    id: str
    doc: str
    section: str
    page_start: int | None
    page_end: int | None
    text: str
    tokens: int


@dataclass
class Chunk:
    id: str
    doc: str
    section: str
    page_start: int | None
    page_end: int | None
    text: str
    tokens: int
    parent_id: str

    @property
    def embed_text(self) -> str:
        """Contextual header improves both dense and rerank relevance for terse clinical text."""
        return f"{self.doc} > {self.section}\n{self.text}"

    @property
    def pages(self) -> str:
        if self.page_start is None:
            return ""
        if self.page_end in (None, self.page_start):
            return f"p.{self.page_start}"
        return f"pp.{self.page_start}-{self.page_end}"


@dataclass
class Section:
    heading: str
    blocks: list[Block]


def _sections(doc: ParsedDoc) -> list[Section]:
    secs: list[Section] = []
    cur = Section(doc.name, [])
    for b in doc.blocks:
        if b.kind == "heading":
            if cur.blocks:
                secs.append(cur)
            cur = Section(b.text, [])
        else:
            cur.blocks.append(b)
    if cur.blocks:
        secs.append(cur)
    return secs


def _merge_tiny(secs: list[Section], counter: TokenCounter, min_tokens: int) -> list[Section]:
    sizes = counter.count_many([" ".join(b.text for b in s.blocks) for s in secs])
    out: list[Section] = []
    carry: Section | None = None
    for s, n in zip(secs, sizes):
        if carry is not None:
            s = Section(s.heading, [Block(carry.heading, None, "para"), *carry.blocks, *s.blocks])
            carry = None
            n += min_tokens  # merged result is no longer "tiny"
        if n < min_tokens and s is not secs[-1]:
            carry = s
            continue
        out.append(s)
    if carry is not None:
        out.append(carry)
    return out


def _units(sec: Section, counter: TokenCounter, limit: int) -> list[Unit]:
    raw: list[tuple[str, int | None, bool]] = []
    for b in sec.blocks:
        if b.kind == "table":
            for i, row in enumerate(b.text.split("\n")):
                raw.append((row, b.page, i == 0))
        else:
            for i, s in enumerate(split_sentences(b.text)):
                raw.append((s, b.page, i == 0))
    counts = counter.count_many([r[0] for r in raw])
    units: list[Unit] = []
    for (text, page, newp), n in zip(raw, counts):
        if n <= limit:
            units.append(Unit(text, page, n, newp))
            continue
        words = text.split()  # a single over-long sentence/row: split by words
        pieces = math.ceil(n / limit)
        per = math.ceil(len(words) / pieces)
        for i in range(0, len(words), per):
            seg = " ".join(words[i:i + per])
            units.append(Unit(seg, page, max(1, math.ceil(n / pieces)), newp and i == 0))
    return units


def _pack(units: list[Unit], limit: int, overlap: int) -> list[list[Unit]]:
    groups: list[list[Unit]] = []
    i, n = 0, len(units)
    while i < n:
        j, tot = i, 0
        while j < n and (j == i or tot + units[j].tokens <= limit):
            tot += units[j].tokens
            j += 1
        groups.append(units[i:j])
        if j >= n:
            break
        k, ov = j, 0
        while k - 1 > i and ov + units[k - 1].tokens <= overlap:
            k -= 1
            ov += units[k].tokens
        i = k
    return groups


def _join(units: list[Unit]) -> str:
    out = ""
    for u in units:
        out += (("\n" if u.new_para else " ") if out else "") + u.text
    return out


def _pages(units: list[Unit]) -> tuple[int | None, int | None]:
    pages = [u.page for u in units if u.page is not None]
    return (min(pages), max(pages)) if pages else (None, None)


def build_chunks(doc: ParsedDoc, doc_idx: int, counter: TokenCounter, p: Params
                 ) -> tuple[list[Chunk], dict[str, Parent]]:
    chunks: list[Chunk] = []
    parents: dict[str, Parent] = {}
    secs = _merge_tiny(_sections(doc), counter, p.min_section_tokens)
    for sec in secs:
        units = _units(sec, counter, p.child_tokens)
        if not units:
            continue
        for pgroup in _pack(units, p.parent_tokens, 0):
            pid = f"d{doc_idx}-p{len(parents)}"
            ps, pe = _pages(pgroup)
            parents[pid] = Parent(pid, doc.name, sec.heading, ps, pe, _join(pgroup),
                                  sum(u.tokens for u in pgroup))
            for cgroup in _pack(pgroup, p.child_tokens, p.child_overlap):
                cs, ce = _pages(cgroup)
                chunks.append(Chunk(f"d{doc_idx}-c{len(chunks)}", doc.name, sec.heading, cs, ce,
                                    _join(cgroup), sum(u.tokens for u in cgroup), pid))
    return chunks, parents
