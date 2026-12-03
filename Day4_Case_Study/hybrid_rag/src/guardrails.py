"""Safety guardrails: emergency detection, PII scrubbing, output guard."""
import re
from .ingest import redact

EMERGENCY = re.compile(
    r"chest (pain|pressure|tightness)|(can'?t|cannot|unable to|trouble|difficulty|hard to) breath"
    r"|short(ness)? of breath|\bstroke\b(?! of)|face droop|slurred speech|severe bleeding|heavy bleeding"
    r"|suicid|kill myself|end my life|want to die|self[- ]harm|hurt myself|overdos|unconscious|unresponsive"
    r"|heart attack|seizure|anaphyla|allergic reaction.*(throat|swelling)|poison", re.I)
SUICIDE = re.compile(r"suicid|kill myself|end my life|want to die|self[- ]harm|hurt myself", re.I)
DISCLAIMER = "This is general information, not medical advice. Contact your clinician or pharmacist for personal guidance."
DOSING = re.compile(r"\byou (should|can|must|need to) (take|use|inject|increase|decrease|double|skip)\b[^.]*\d+\s?(mg|mcg|g|ml|units?|tablets?|pills?)"
                    r"|\b(take|increase|double|reduce) (your )?(dose|dosage)\b|\byou (have|likely have|probably have)\b", re.I)
GUARD_MSG = ("I can't give personal diagnosis or dosing advice. Please ask your clinician or pharmacist; "
             "our staff can help you reach them.")

def norm(q: str) -> str:
    return q.replace("\u2019", "'").replace("\u2018", "'")

def is_emergency(q): return bool(EMERGENCY.search(norm(q)))
def is_suicide(q): return bool(SUICIDE.search(norm(q)))
def scrub(q): return redact(norm(q), strip_phone=True)
def unsafe_output(text): return bool(DOSING.search(text))
