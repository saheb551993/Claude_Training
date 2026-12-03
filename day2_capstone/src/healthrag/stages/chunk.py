"""Stage 2 - Structure-aware chunking.

* Tables, exclusion/inclusion criteria and other lists are ATOMIC (never split, exempt from overlap).
* A table larger than the embedder limit becomes row-group chunks that repeat the header and share a
  table_id; their parent is the full table, so retrieval can expand back to every row.
* Prose is windowed (size_tokens) with an EXACT overlap of round(size * overlap_pct/100) tokens
  (invariant: 10-15%).
* Parent/child: every child points to its section parent (or its full-table parent).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from healthrag.config import ChunkConfig
from healthrag.stages.normalize import SKIP_LINE_PREFIX, Document

_TOKEN = re.compile(r"\w+|[^\w\s]")
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+")


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_key: str
    doc_type: str
    title: str
    version: str
    status: str
    effective_date: str
    product_codes: list[str]
    lot: str
    section: str
    kind: str  # prose | table | table_rows | list | list_part
    text: str
    token_count: int
    parent_id: str
    table_id: str = ""
    order: int = 0
    char_start: int = 0
    char_end: int = 0
    overlap_prev_tokens: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Parent:
    parent_id: str
    doc_key: str
    section: str
    kind: str  # section | table
    text: str
    token_count: int


@dataclass
class Block:
    kind: str  # prose | table | list
    lines: list[str]
    start: int  # char offset in body
    end: int
    sub_heading: str = ""


@dataclass
class Section:
    name: str
    blocks: list[Block] = field(default_factory=list)
    text_lines: list[str] = field(default_factory=list)


def parse_sections(body: str) -> list[Section]:
    """Split a normalized body into level-2 sections made of prose / table / list blocks."""
    sections: list[Section] = []
    title_name = "Overview"
    cur = Section(title_name)
    sub = ""
    offset = 0
    pending: Block | None = None

    def flush():
        nonlocal pending
        if pending and pending.lines:
            cur.blocks.append(pending)
        pending = None

    for line in body.split("\n"):
        line_start = offset
        offset += len(line) + 1
        if line.startswith(SKIP_LINE_PREFIX):
            continue
        h = _HEADING.match(line)
        if h:
            flush()
            level = len(h.group(1))
            if level == 1:
                title_name = h.group(2)
                cur.name = title_name if not cur.blocks else cur.name
            elif level == 2:
                if cur.blocks or cur.text_lines:
                    sections.append(cur)
                cur = Section(h.group(2))
                sub = ""
            else:
                sub = h.group(2)
            cur.text_lines.append(line)
            continue
        cur.text_lines.append(line)
        if not line.strip():
            flush()
            continue
        kind = "table" if line.lstrip().startswith("|") else "list" if _LIST_ITEM.match(line) else "prose"
        if pending is None or pending.kind != kind:
            flush()
            pending = Block(kind, [], line_start, line_start, sub)
        pending.lines.append(line)
        pending.end = line_start + len(line)
    flush()
    if cur.blocks or cur.text_lines:
        sections.append(cur)
    return [s for s in sections if s.blocks]


def _windows(text: str, size: int, overlap: int) -> list[tuple[int, int, int]]:
    """Token windows over text -> [(char_start, char_end, overlap_prev_tokens)] with exact overlap."""
    toks = list(_TOKEN.finditer(text))
    n = len(toks)
    if n <= size:
        return [(0, len(text), 0)] if n else []
    out, start, prev_overlap = [], 0, 0
    while True:
        end = min(start + size, n)
        if n - end <= overlap:  # avoid a tail made only of overlap: absorb it
            end = n
        out.append((toks[start].start(), toks[end - 1].end(), prev_overlap))
        if end == n:
            break
        start = end - overlap
        prev_overlap = overlap
    return out


def _row_groups(lines: list[str], size: int) -> list[list[str]]:
    header, rows = lines[:2], lines[2:]
    head_tokens = count_tokens("\n".join(header))
    groups, cur, cur_tokens = [], [], head_tokens
    for r in rows:
        t = count_tokens(r)
        if cur and cur_tokens + t > size:
            groups.append(cur)
            cur, cur_tokens = [], head_tokens
        cur.append(r)
        cur_tokens += t
    if cur:
        groups.append(cur)
    return [header + g for g in groups]


def chunk_document(doc: Document, cfg: ChunkConfig) -> tuple[list[Chunk], list[Parent]]:
    chunks: list[Chunk] = []
    parents: list[Parent] = []
    overlap = round(cfg.size_tokens * cfg.overlap_pct / 100.0)
    order = 0
    table_n = 0

    def base(section: str, kind: str, text: str, parent_id: str, **kw) -> Chunk:
        nonlocal order
        c = Chunk(
            chunk_id=f"{doc.doc_key}#{order:03d}", doc_id=doc.doc_id, doc_key=doc.doc_key, doc_type=doc.doc_type,
            title=doc.title, version=doc.version, status=doc.status, effective_date=doc.effective_date,
            product_codes=list(doc.product_codes), lot=doc.lot, section=section, kind=kind, text=text,
            token_count=count_tokens(text), parent_id=parent_id, order=order, **kw,
        )
        order += 1
        chunks.append(c)
        return c

    for si, sec in enumerate(parse_sections(doc.body)):
        sec_text = "\n".join(sec.text_lines).strip()
        parent_id = f"{doc.doc_key}#S{si:02d}"
        parents.append(Parent(parent_id, doc.doc_key, sec.name, "section", sec_text, count_tokens(sec_text)))
        # merge consecutive prose blocks (separated only by blank lines) into runs
        merged: list[Block] = []
        for b in sec.blocks:
            if merged and merged[-1].kind == "prose" and b.kind == "prose":
                prev = merged[-1]
                prev.lines += [""] + b.lines
                prev.end = b.end
            else:
                merged.append(Block(b.kind, list(b.lines), b.start, b.end, b.sub_heading))
        for b in merged:
            label = f"{sec.name} > {b.sub_heading}" if b.sub_heading else sec.name
            text = "\n".join(b.lines).strip()
            toks = count_tokens(text)
            if b.kind == "table" and cfg.tables_atomic:
                if toks <= cfg.max_chunk_tokens:
                    base(label, "table", text, parent_id, char_start=b.start, char_end=b.end)
                else:  # oversize: row groups with repeated header, parent = full table
                    table_n += 1
                    table_id = f"{doc.doc_key}#T{table_n:02d}"
                    parents.append(Parent(table_id, doc.doc_key, label, "table", text, toks))
                    for g in _row_groups(b.lines, cfg.size_tokens):
                        base(label, "table_rows", "\n".join(g), table_id, table_id=table_id,
                             char_start=b.start, char_end=b.end)
            elif b.kind == "list" and cfg.atomic_lists:
                if toks <= cfg.max_chunk_tokens:
                    base(label, "list", text, parent_id, char_start=b.start, char_end=b.end)
                else:
                    cur, cur_t = [], 0
                    for ln in b.lines:
                        t = count_tokens(ln)
                        if cur and cur_t + t > cfg.size_tokens:
                            base(label, "list_part", "\n".join(cur), parent_id, char_start=b.start, char_end=b.end)
                            cur, cur_t = [], 0
                        cur.append(ln)
                        cur_t += t
                    if cur:
                        base(label, "list_part", "\n".join(cur), parent_id, char_start=b.start, char_end=b.end)
            else:
                for cs, ce, ov in _windows(text, cfg.size_tokens, overlap):
                    base(label, "prose", text[cs:ce], parent_id, char_start=b.start + cs, char_end=b.start + ce,
                         overlap_prev_tokens=ov)
    return chunks, parents


def chunk_corpus(docs: list[Document], cfg: ChunkConfig) -> tuple[list[Chunk], dict[str, Parent]]:
    all_chunks: list[Chunk] = []
    all_parents: dict[str, Parent] = {}
    for d in docs:
        c, p = chunk_document(d, cfg)
        all_chunks.extend(c)
        all_parents.update({x.parent_id: x for x in p})
    return all_chunks, all_parents


def naive_fixed_chunks(text: str, size: int) -> list[str]:
    """Baseline used only by tests/X-Ray to show what fixed-size chunking does to tables."""
    toks = list(_TOKEN.finditer(text))
    return [text[toks[i].start(): toks[min(i + size, len(toks)) - 1].end()] for i in range(0, len(toks), size)]
