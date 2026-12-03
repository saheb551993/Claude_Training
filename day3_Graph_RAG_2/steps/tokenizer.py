"""Step 3 - Tokenization: token counts per chunk, enforce the model's max length."""
from config import MAX_TOKENS


def tokenize_chunks(chunks: list[dict], tokenizer) -> tuple[list[dict], dict]:
    counts, truncated = [], 0
    for c in chunks:
        ids = tokenizer.encode(c["text"], add_special_tokens=True)
        if len(ids) > MAX_TOKENS:  # hard limit of the embedding model
            ids = ids[:MAX_TOKENS]
            c["text"] = tokenizer.decode(ids, skip_special_tokens=True)
            truncated += 1
        c["n_tokens"] = len(ids)
        counts.append(len(ids))
    stats = {"total_tokens": sum(counts), "avg_tokens": (sum(counts) / len(counts)) if counts else 0.0,
             "max_tokens": max(counts, default=0), "truncated": truncated}
    return chunks, stats
