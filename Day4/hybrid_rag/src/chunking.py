"""Step 2: semantic + entity-aware chunking."""
import re
from dataclasses import dataclass, field
import numpy as np
from . import config
from .tokenization import count_tokens

ENTITY_LEXICON = {
    "Drug": ["warfarin", "ibuprofen", "aspirin", "metformin", "lisinopril"],
    "Condition": ["atrial fibrillation", "blood clots", "type 2 diabetes", "pain", "fever", "chest pain", "stroke"],
    "Procedure": ["mri", "ct scan", "ct scans"],
    "Policy": ["plan gold", "prior authorization", "copay", "deductible"],
}
_PATTERNS = [(t, e, re.compile(r"\b" + re.escape(e) + r"\b", re.I)) for t, v in ENTITY_LEXICON.items() for e in v]

def extract_entities(text):
    seen = {}
    for t, e, p in _PATTERNS:
        for m in p.finditer(text):
            seen[e.lower()] = (t, m.span())
    return {k: v[0] for k, v in seen.items()}

@dataclass
class Chunk:
    id: str
    text: str
    doc_id: str
    source: str
    doc_type: str
    entities: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

def _sentences(text):
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        out += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line) if s]
    return out

def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)

def semantic_chunks(sentences, embed_fn, threshold=None, max_tokens=None):
    """Greedy merge: start new chunk when similarity to the running chunk drops or budget exceeded.
    Never breaks a sentence, so entity+dosage spans stay together."""
    threshold = config.cfg['chunking']['sim_threshold'] if threshold is None else threshold
    max_tokens = max_tokens or config.cfg['chunking']['chunk_size_tokens']
    if not sentences:
        return []
    vecs = embed_fn(sentences)
    chunks, cur, cur_vec = [], [sentences[0]], vecs[0]
    for s, v in zip(sentences[1:], vecs[1:]):
        too_big = count_tokens(" ".join(cur + [s])) > max_tokens
        sim = float(_unit(cur_vec) @ _unit(v))
        if too_big or sim < threshold:
            chunks.append(" ".join(cur)); cur, cur_vec = [s], v
        else:
            cur.append(s); cur_vec = cur_vec + v
    chunks.append(" ".join(cur))
    # merge undersized chunks into their predecessor
    mn, merged = config.cfg['chunking']['min_chunk_tokens'], []
    for c in chunks:
        if merged and count_tokens(c) < mn and count_tokens(merged[-1] + " " + c) <= max_tokens:
            merged[-1] += " " + c
        else:
            merged.append(c)
    return merged

def chunk_documents(docs, embed_fn):
    out = []
    for d in docs:
        if d.doc_type == "image":
            continue
        # section = heading-delimited block; heading is carried into every chunk
        sections = re.split(r"(?m)^#{1,3} ", d.text)
        title = None
        for sec in filter(str.strip, sections):
            head, _, body = sec.partition("\n")
            if title is None and not body.strip() and len(sections) > 2:
                title = head.strip(); continue   # document title: carried into every chunk as a breadcrumb, not its own chunk
            sents = _sentences(body) or [head]
            for i, txt in enumerate(semantic_chunks(sents, embed_fn)):
                full = f"{title + ' > ' if title else ''}{head.strip()}: {txt}"
                out.append(Chunk(f"{d.id}-{len(out)}", full, d.id, d.source, d.doc_type,
                                 extract_entities(full), dict(d.metadata)))
    return out
