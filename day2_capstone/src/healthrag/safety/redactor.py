"""Local PHI/PII redaction. Runs BEFORE any external LLM call (and again over generated output, G9).

Typed placeholders replace identifiers. Spans of the original are never stored or returned; callers get entity COUNTS
only. Study identifiers (protocol, SOP, lot, deviation, product codes), doses and ISO study dates are left intact.

Known limit (documented, tested): names are recognised by CUES ('Patient', 'Mr', 'Name:', 'named') or by a
'First Last, DOB/MRN/SSN' shape. A bare, lowercase name with no cue ('john smith had a rash') cannot be detected by regex.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from healthrag.safety.textnorm import clean

_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DATE = rf"(?:\d{{1,2}}[/\-.]\d{{1,2}}[/\-.]\d{{2,4}}|\d{{4}}-\d{{2}}-\d{{2}}|{_MONTH}\.?\s+\d{{1,2}},?\s+\d{{4}}|\d{{1,2}}\s+{_MONTH}\.?\s+\d{{4}})"

STOPWORDS = {"information", "leaflet", "population", "safety", "number", "data", "monitor", "monitoring", "study",
             "protocol", "sheet", "matter", "consent", "narrative", "listing", "profile", "reported", "identification",
             "id", "visit", "level", "group", "cohort", "status", "outcome", "record", "records", "has", "had", "with", "who", "and"}
ACRONYMS = {"SAE", "AE", "DOB", "MRN", "SSN", "ALT", "ULN", "QA", "QC", "PV", "SOP", "CAPA", "OOS", "IV", "SC", "DLT", "MI", "CVA",
            "HIV", "ECG", "BMI", "ID", "PHI", "PII", "NA", "TBD", "ICU", "ER"}

PATTERNS: list[tuple[str, re.Pattern, bool]] = [
    ("EMAIL", re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), True),
    ("SSN", re.compile(r"(?i)\b(?:ssn|social\s+security(?:\s+(?:number|no\.?))?)\b\s*(?:is|:|#|=)?\s*\d{3}[-\s]?\d{2}[-\s]?\d{4}\b|(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), True),
    ("MRN", re.compile(r"(?i)\b(?:mrn|medical\s+record(?:\s+(?:number|no\.?))?)\b\s*(?:is|are|:|=|#)?\s*(?:mrn\s*)?(?=[A-Z0-9\-]*\d)[A-Z0-9\-]{5,14}\b"), True),
    ("DOB", re.compile(rf"(?i)\b(?:DOB|D\.O\.B\.?|date\s+of\s+birth|born(?:\s+on)?)\b\s*(?:is|:|-|=)?\s*{_DATE}|(?i:\bborn\s+in\s+\d{{4}}\b)"), True),
    ("PHONE", re.compile(r"(?<![\w-])(?:\(\d{3}\)\s?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?![\w-])|"
                         r"(?i:\b(?:phone|tel|telephone|mobile|cell|call|fax|reach)\b)(?:\s+(?:me|us))?(?:\s+(?:number|no\.?))?(?:\s+(?:on|at|is))?\s*[:#]?\s*\+?\d[\d\s().-]{8,16}\d(?!\w)|"
                         r"(?<!\d)[2-9]\d{2}[2-9]\d{6}(?!\d)"), True),
    ("ADDRESS", re.compile(r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct|Way)\b\.?"), True),
    ("IPADDR", re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"), True),
    ("URL", re.compile(r"(?i)\bhttps?://[^\s)]+"), True),
]
_CUE = re.compile(r"(?i)\b(?:patient|pt|participant|subject|mr|mrs|ms|miss|mx|name(?:\s+is)?|named|called|known\s+as)\b\.?[:\s]+")
_TOKEN = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*")
_BIGRAM = re.compile(r"\b([^\W\d_a-z][^\W\d_A-Z]+(?:['’\-][^\W\d_]+)*(?:[ ]+[^\W\d_a-z][^\W\d_A-Z]+(?:['’\-][^\W\d_]+)*)+)(?=\s*,?\s*(?i:DOB|D\.O\.B|born|MRN|SSN)\b)")


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def entity_types(self) -> list[str]:
        return sorted(self.counts)


def _is_name_token(tok: str) -> bool:
    if tok.lower() in STOPWORDS or tok in ACRONYMS:
        return False
    return tok[0].isupper()


def _redact_cued_names(text: str) -> tuple[str, int]:
    out, pos, n = [], 0, 0
    for m in _CUE.finditer(text):
        if m.start() < pos:
            continue
        end, last, count = m.end(), m.end(), 0
        while count < 3:
            t = _TOKEN.match(text, end)
            if not t or not _is_name_token(t.group(0)):
                break
            last, count = t.end(), count + 1
            gap = re.match(r"[ ]+", text[last:])
            if not gap:
                break
            end = last + gap.end()
        if count:
            out.append(text[pos:m.end()] + "[NAME]")
            pos, n = last, n + 1
    out.append(text[pos:])
    return "".join(out), n


def redact(text: str) -> RedactionResult:
    text = clean(text)  # NFKC + strip zero-width/format chars so obfuscated identifiers cannot slip through
    counts: dict[str, int] = {}
    text, n = _redact_cued_names(text)
    text, n2 = _BIGRAM.subn("[NAME]", text)
    if n + n2:
        counts["NAME"] = n + n2
    for entity, rx, _ in PATTERNS:
        text, k = rx.subn(f"[{entity}]", text)
        if k:
            counts[entity] = counts.get(entity, 0) + k
    return RedactionResult(text, counts)


def contains_phi(text: str) -> list[str]:
    """High-confidence PHI types present in text (validator G9 on generated output)."""
    text = clean(text)
    return sorted({e for e, rx, hi in PATTERNS if hi and rx.search(text)})
