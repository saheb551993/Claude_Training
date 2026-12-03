"""Step 2 - Chunking: section-aware, sentence-packed, token-budgeted with overlap."""
import re

_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")


def chunk_documents(docs: list[dict], chunk_size: int, chunk_overlap: int, count_tokens) -> list[dict]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    chunks = []
    for d in docs:
        sents = [s.strip() for s in _SENT.split(d["text"]) if s.strip()]
        sizes = [count_tokens(s) for s in sents]
        i, n_in_source = 0, 0
        pieces = []
        while i < len(sents):
            j, total = i, 0
            while j < len(sents) and (total + sizes[j] <= chunk_size or j == i):
                total += sizes[j]
                j += 1
            pieces.append(" ".join(sents[i:j]))
            if j >= len(sents):
                break
            # step back to create overlap (in tokens), but always make progress
            back, k = 0, j
            while k - 1 > i and back + sizes[k - 1] <= chunk_overlap:
                k -= 1
                back += sizes[k]
            i = max(k, i + 1)
        for p in pieces:
            chunks.append({"id": f"{d['source']}#{len(chunks)}", "doc_id": d["id"], "source": d["source"],
                           "section": d["section"], "text": p})
    return chunks
