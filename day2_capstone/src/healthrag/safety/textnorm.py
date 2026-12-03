"""Input text hygiene shared by the redactor, triage rules and evidence scanning.

clean(): NFKC + drop invisible/format characters (zero-width, bidi) - safe to apply to text that is sent onward.
fold():  clean() + map common Cyrillic/Greek lookalikes to Latin + collapse whitespace - used ONLY for rule matching
         (never sent onward), so obfuscated 'Ignоre'/'Ｉｇｎｏｒｅ'/zero-width tricks cannot dodge the regexes.
"""
from __future__ import annotations

import re
import unicodedata

_CONFUSABLES = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g",
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S", "К": "K", "М": "M", "Н": "H", "В": "B",
    "α": "a", "ο": "o", "ρ": "p", "ν": "v", "ι": "i", "κ": "k", "τ": "t", "Α": "A", "Β": "B", "Ε": "E", "Ι": "I", "Ο": "O", "Ρ": "P", "Τ": "T",
}
_TABLE = str.maketrans(_CONFUSABLES)
_WS = re.compile(r"\s+")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in text if unicodedata.category(ch) not in ("Cf", "Cc") or ch in "\n\t\r")


def fold(text: str) -> str:
    text = clean(text)
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text) if unicodedata.category(ch) != "Mn")
    return _WS.sub(" ", text.translate(_TABLE)).strip()
