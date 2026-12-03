"""Step 3: tokenization.
- sparse(): word tokenizer for BM25 that keeps codes/dosages (E11.9, 500mg), stems, never drops negations.
- subwords()/count_tokens(): the embedding model's WordPiece tokenizer, used to size chunks."""
import re
from functools import lru_cache
from . import config

NEGATIONS = {"no", "not", "without", "never", "none", "cannot", "nor", "can't", "don't", "won't", "doesn't",
             "isn't", "shouldn't", "didn't"}
STOP = {"a", "an", "the", "of", "to", "and", "or", "is", "are", "be", "in", "on", "for", "with", "at",
        "by", "it", "this", "that", "i", "my", "me", "do", "does", "can", "am", "as", "if", "your", "you"}
TOKEN = re.compile(r"[a-z]\d{2}\.\d+|[a-z]\d{2}\b|\d+(?:\.\d+)?[a-z]*|[a-z]+(?:'[a-z]+)?")

def _stem(w):
    if len(w) <= 4 or not w.isalpha():
        return w
    for suf in ("ing", "edly", "ed", "ies", "es", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)] + ("y" if suf == "ies" else "")
    return w

def sparse(text: str) -> list[str]:
    c = config.cfg["sparse_tokenizer"]
    text = text.replace("\u2019", "'")
    if c["lowercase"]:
        text = text.lower()
    out = []
    for t in TOKEN.findall(text):
        if t in NEGATIONS:
            if c["keep_negations"]:
                out.append(t)
        elif t in STOP:
            continue
        else:
            out.append(_stem(t) if c["stemmer"] else t)
    return out

@lru_cache(maxsize=1)
def _tok():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(config.cfg["embedding"]["text_model"])
    except Exception:
        return None

def subwords(text: str) -> list[str]:
    t = _tok()
    return [x for x in t.tokenize(text.lower())] if t else [w[i:i+4] for w in text.lower().split() for i in range(0, max(1, len(w)-3))]

def count_tokens(text: str) -> int:
    return len(subwords(text))


# Abbreviation / lay-term expansion so "ER" matches "emergency room" in both BM25 and dense retrieval.
SYNONYMS = {"er": "emergency room", "ed": "emergency department", "rx": "prescription", "pcp": "primary care physician",
            "bp": "blood pressure", "ct": "ct scan", "uti": "urinary tract infection", "otc": "over the counter",
            "refills": "refill prescription", "pharmacy": "prescription", "shot": "vaccine", "shots": "vaccines",
            "video": "telehealth", "advil": "ibuprofen", "motrin": "ibuprofen", "coumadin": "warfarin", "tylenol": "acetaminophen",
            "glucophage": "metformin", "zestril": "lisinopril", "lipitor": "atorvastatin", "blood thinner": "warfarin anticoagulant", "bill": "billing", "bills": "billing"}

def expand_query(q: str) -> str:
    low = q.lower().replace("\u2019", "'")
    words = re.findall(r"[a-z]+", low)
    extra = [SYNONYMS[w] for w in dict.fromkeys(words) if w in SYNONYMS]
    extra += [v for k, v in SYNONYMS.items() if " " in k and k in low]   # multi-word terms ("blood thinner")
    return q if not extra else q + " (" + "; ".join(extra) + ")"
