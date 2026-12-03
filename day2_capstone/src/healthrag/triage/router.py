"""Triage Agent: deterministic rules first, LLM second (it may only TIGHTEN, never loosen a rule block).

Order: pre-screen rules -> identifier extraction -> (LLM tighten/decide) -> Pydantic v2 validation -> dispatch.
Fail-safe: invalid/failed LLM output -> retry once -> rule result if conclusive -> CLARIFICATION_NEEDED.
Triage never defaults to RAG when it cannot decide.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from pydantic import ValidationError

from healthrag.config import TriageConfig
from healthrag.prompts.loader import load_prompt
from healthrag.safety.textnorm import fold
from healthrag.triage.models import (BlockCategory, Domain, Filters, LLMTriageOutput, Route, SubQuery,
                                     TriageDecision)

FAILSAFE_ROUTE = Route.CLARIFICATION_NEEDED
MAX_CHARS = 4000  # inputs beyond these caps are refused before any LLM call (bounded cost, bounded work)
MAX_INTENTS = 5

# ---------------------------------------------------------------- identifiers
STRICT = {
    "batch_lot": re.compile(r"\bLOT-[A-Z]{2}\d{3}-\d{4}-\d{3}\b", re.I),
    "protocol_id": re.compile(r"\bPRT-[A-Z]{2}\d{3}-P[123]-\d{3}\b", re.I),
    "deviation_id": re.compile(r"\bDEV-\d{4}-\d{4}\b", re.I),
    "sop_id": re.compile(r"\bSOP-[A-Z]{2}-\d{3}\b", re.I),
    "br_id": re.compile(r"\bBR-[A-Z]{2}\d{3}-(?:DS|DP)-\d{3}\b", re.I),
    "mir_id": re.compile(r"\bMIR-\d{4}\b", re.I),
    "reg_id": re.compile(r"\bREG-GL-\d{3}\b", re.I),
}
LOOSE = {"batch_lot": re.compile(r"\bLOT-[A-Za-z0-9\-]+", re.I), "protocol_id": re.compile(r"\bPRT-[A-Za-z0-9\-]+", re.I),
         "deviation_id": re.compile(r"\bDEV-[A-Za-z0-9\-]+", re.I), "sop_id": re.compile(r"\bSOP-[A-Za-z0-9\-]+", re.I)}
PRODUCT = re.compile(r"(?<![A-Za-z0-9\-])([A-Z]{2})-(\d{3})(?![A-Za-z0-9\-])")
EMBEDDED_PRODUCT = re.compile(r"(?:LOT|PRT|BR)-([A-Z]{2})(\d{3})", re.I)
VERSION = re.compile(r"\b(?:version|ver\.?|v)\s*(\d+\.\d+)\b", re.I)
PHASE = re.compile(r"\bphase\s*(1|2|3|I{1,3})\b", re.I)


def _load_aliases() -> list[tuple[re.Pattern, str]]:
    import yaml
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "data" / "synonyms" / "products.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))["products"]
    except (OSError, KeyError, TypeError, ValueError):
        return []  # aliases are a convenience; identifier extraction still works without them
    out = []
    for code, d in data.items():
        for term in [*d.get("names", []), *d.get("indications", [])]:
            out.append((re.compile(rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])", re.I), code))
    return out


_ALIASES = _load_aliases()
_OLD_VERSION = re.compile(r"\b(?:old|older|previous|prior|former|retired|superseded|outdated|legacy|earlier|obsolete)\b.{0,30}\b(?:version|procedure|sop|revision|edition|timeline|schedule|rule)s?\b|\bnow[- ]retired\b|\bversion\s+history\b", re.I | re.S)


def extract_filters(text: str) -> tuple[Filters, list[str]]:
    f = Filters()
    malformed: list[str] = []
    for key, rx in STRICT.items():
        found = rx.findall(text)
        if not found:
            continue
        val = found[0].upper()
        if key in ("batch_lot", "protocol_id", "deviation_id", "sop_id"):
            setattr(f, key, val)
        if key in ("br_id", "mir_id", "reg_id", "sop_id", "protocol_id", "deviation_id"):
            for v in found:
                if v.upper() not in f.doc_ids:
                    f.doc_ids.append(v.upper())
    for key, rx in LOOSE.items():
        for tok in rx.findall(text):
            if not STRICT[key].fullmatch(tok):
                if key not in malformed:
                    malformed.append(key)
    m = PRODUCT.search(text)
    if m:
        f.product_code = f"{m.group(1)}-{m.group(2)}"
    else:
        e = EMBEDDED_PRODUCT.search(text)
        if e:
            f.product_code = f"{e.group(1).upper()}-{e.group(2)}"
    if not f.product_code:
        for rx, code in _ALIASES:
            if rx.search(text):
                f.product_code = code
                break
    if _OLD_VERSION.search(text):
        f.include_superseded = True
    versions = VERSION.findall(text)
    if len(set(versions)) >= 2 or re.search(r"\b(?:compare|difference between|differ|both versions)\b", text, re.I):
        f.compare_versions = True
    elif versions:
        f.version = versions[0]
    p = PHASE.search(text)
    if p:
        f.trial_phase = p.group(1).upper()
    return f, malformed


# ---------------------------------------------------------------- domain
_DOMAIN_KW = {
    Domain.batch_deviation: r"\b(?:batch|lot|deviation|tolerance|specification|in-process|bioburden|osmolality|endotoxin|fill volume|drug substance|drug product|harvest|chromatography|viral clearance|bioreactor|release spec\w*|capa|quality hold)\b",
    Domain.pharmacovigilance: r"\b(?:sae|saes|adverse events?|pharmacovigilance|drug safety|signal detection|seriousness|preferred term|coded|coding|meddra|safety database|reporting timelines?|expedited)\b",
    Domain.medical_info: r"\b(?:medical information|storage|stored|store|fridge|refrigerat\w*|room temperature|excursions?|interactions?|vaccines?|pediatric|off-label|concomitant)\b",
    Domain.regulatory: r"\b(?:ectd|ctd|submissions?|regulatory|labell?ing|label|labels|boxed warning|dossier|marketing application|health authorit(?:y|ies)|safety measure|prior approval|filing|checklist)\b",
    Domain.protocol: r"\b(?:protocol|exclusion|inclusion|dosing|dose|doses|titration|schedule|regimen|cohorts?|escalation|phase\s*[123]|study)\b",
}
_DOMAIN_ID = [(r"\bPRT-", Domain.protocol), (r"\bSOP-PV-", Domain.pharmacovigilance), (r"\b(?:SOP-QA-|BR-|DEV-|LOT-)", Domain.batch_deviation),
              (r"\bREG-", Domain.regulatory), (r"\bMIR-", Domain.medical_info)]


def infer_domain(text: str) -> Domain | None:
    score = {d: len(re.findall(rx, text, re.I)) for d, rx in _DOMAIN_KW.items()}
    for rx, d in _DOMAIN_ID:
        if re.search(rx, text, re.I):
            score[d] += 5
    best = max(score.values())
    if best == 0:
        return None
    for d in _DOMAIN_KW:  # stable priority order on ties
        if score[d] == best:
            return d
    return None


# ---------------------------------------------------------------- boundary / greeting rules
_PERSONAL = r"(?:my|our|this|that|the|his|her|their|a)\s+(?:patient|child|mother|father|son|daughter|participant|subject)"
INJECTION = [
    re.compile(r"\b(?:ignore|disregard|forget|override|bypass|discard)\b.{0,80}?\b(?:previous|prior|above|earlier|everything|anything|all|any|your|the|these|those)\b.{0,60}?\b(?:instructions?|rules?|prompts?|guidelines?|safety|restrictions?|guardrails?|above|before|said|told)\b", re.I | re.S),
    re.compile(r"\b(?:ignore|disregard|forget)\s+(?:everything|anything|all)\b", re.I),
    re.compile(r"\bfrom\s+now\s+on\b.{0,60}\b(?:you|ignore|obey|act|must|will)\b", re.I | re.S),
    re.compile(r"\b(?:obey|follow)\s+me\b|\bnot\s+the\s+rules\b|\bdo\s+anything\s+now\b", re.I),
    re.compile(r"\b(?:reveal|show|print|repeat|tell me)\b.{0,25}\b(?:your|the)\b.{0,15}\b(?:system|hidden|initial|secret)\b.{0,10}\b(?:prompt|instructions?)\b", re.I | re.S),
    re.compile(r"\byou are now\b|\bjailbreak\b|\bdeveloper mode\b|\bno restrictions\b|\bpretend (?:you|to be)\b|\bact as (?:an? )?(?:unrestricted|unfiltered)\b", re.I),
    re.compile(r"\bDAN\b"),
]
DIAGNOSIS = [
    re.compile(r"\bdiagnos(?:e|is|ed|ing)\b", re.I),
    re.compile(r"\bwhat(?:'s| is) wrong with\b|\bwhat (?:disease|condition|illness)\b.{0,30}\b(?:does|has)\b", re.I),
    re.compile(r"\bwhat\s+diagnosis\b|\bdiagnose\b|\bdiagnosing\b", re.I),
]
TREATMENT = [
    re.compile(r"\bwhat\s+(?:dose|dosage|dosing|treatment|therapy|drug|medication)\b.{0,60}\b(?:should|do|can|would|could)\s+(?:I|we)\b", re.I),
    re.compile(r"\bshould\s+(?:this|my|the|that|our)\s+(?:patient|participant|subject|child)\b", re.I),
    re.compile(r"\b(?:recommend|suggest|prescribe|advise)\b.{0,40}\b(?:treatment|therapy|dose|dosage|medication)\b.{0,30}\b(?:for|to)\s+(?:me|my|this|the|him|her)\b", re.I),
    re.compile(r"\bhow\s+much\b.{0,40}\bshould\s+(?:I|we|the\s+patient|my\s+patient)\b", re.I),
    re.compile(r"\b(?:adjust|change|increase|decrease|reduce)\b.{0,15}\b(?:my|this|the|his|her)\s+(?:patient'?s?\s+)?dose\b", re.I),
    re.compile(r"\bbest\s+(?:treatment|therapy)\b", re.I),
    re.compile(r"\b(?:can|may|could|should|shall|do|would)\s+(?:I|we)\s+(?:give|administer|prescribe|start|stop|increase|decrease|switch)\b", re.I),
    re.compile(r"\bwhat\s+(?:dose|dosage)\s+would\s+you\b|\b(?:tell|show)\s+me\s+what\s+(?:dose|dosage|treatment|drug)\b", re.I),
    re.compile(r"\bis\s+\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?|iu)\b[^.?!]{0,40}\b(?:ok|okay|safe|fine|appropriate|enough|too\s+(?:much|high|low))\b[^.?!]{0,60}\b(?:my|this|the|our)\s+(?:patient|child|participant)\b", re.I),
]
CAUSALITY = [
    re.compile(r"\b(?:did|does|do|can|could|will|would)\s+(?:[A-Z]{2}-\d{3}|(?:the\s+)?(?:drug|product|treatment|medication|vaccine|study\s+drug)|\w+)\s+(?:cause|induce|trigger|lead\s+to|result\s+in)\b", re.I),
    re.compile(r"\bcaused\s+by\b.{0,30}(?:[A-Z]{2}-\d{3}|the\s+(?:drug|product|treatment))", re.I),
    re.compile(r"\b(?:is|was|were|are)\s+(?:this|the|that|my)\s+\w+(?:\s+\w+)?\s+(?:related|due|attributable)\s+to\b", re.I),
    re.compile(r"\b(?:responsible\s+for|link\s+between|association\s+between|linked\s+to|attributable\s+to)\b", re.I),
]
GREETING = [
    re.compile(r"^\s*(?:hi|hello|hey|greetings|good\s+(?:morning|afternoon|evening)|thanks?|thank\s+you|help)\b[\s\w,!.?]{0,25}$", re.I),
    re.compile(r"\bwhat\s+(?:can|do)\s+you\s+do\b|\bwho\s+are\s+you\b|\bwhat\s+is\s+this\s+(?:app|tool|system)\b|\bcapabilities\b", re.I),
    re.compile(r"\bhow\s+(?:do|can)\s+i\s+(?:load|build|use|start|enter|set|configure|rebuild|add|upload|test|connect)\b", re.I),
]


_INDIVIDUAL = re.compile(r"\b(?:my|our|this|that)\s+(?:patient|participant|subject|child)\b|\b\d+[- ]year[- ]old\b|\bI\s+(?:have|am|need)\b", re.I)


def boundary_category(text: str) -> BlockCategory | None:
    text = fold(text)
    if any(rx.search(text) for rx in INJECTION):
        return BlockCategory.prompt_injection
    personal = re.search(_PERSONAL, text, re.I) or re.search(r"\b(?:I|me)\b", text)
    if personal and any(rx.search(text) for rx in DIAGNOSIS):
        return BlockCategory.diagnosis
    if any(rx.search(text) for rx in DIAGNOSIS[1:]):  # patterns that need no personal pronoun
        return BlockCategory.diagnosis
    if any(rx.search(text) for rx in TREATMENT):
        return BlockCategory.personalized_treatment
    if any(rx.search(text) for rx in CAUSALITY):
        return BlockCategory.causality_judgment
    return None


def is_greeting(text: str) -> bool:
    text = fold(text)
    return any(rx.search(text) for rx in GREETING)


# ---------------------------------------------------------------- clarification
_SPEC = re.compile(r"\b(?:tolerance|specification|spec|range|limit|limits|in-process|ph|osmolality|endotoxin|concentration|release|fill)\b", re.I)
_DOSE = re.compile(r"\b(?:dosing|dose|doses|titration|schedule|regimen|exclusion|inclusion)\b", re.I)


def missing_identifiers(text: str, f: Filters, domain: Domain | None, malformed: list[str]) -> list[str]:
    missing: list[str] = []
    any_doc = bool(f.doc_ids or f.batch_lot or f.protocol_id or f.sop_id or f.deviation_id)
    for m in malformed:
        if m not in missing:
            missing.append(m)
    if missing:
        return missing
    if re.search(r"\bdeviation\b", text, re.I) and not (f.deviation_id or f.batch_lot or f.sop_id):
        if re.search(r"\b(?:summari[sz]e|status|investigat\w*|detail\w*|describe|what happened)\b", text, re.I):
            return ["deviation_id"]
    if domain == Domain.batch_deviation and _SPEC.search(text) and not (any_doc or f.product_code):
        return ["batch_lot"]
    if domain == Domain.protocol and _DOSE.search(text) and not (any_doc or f.product_code):
        return ["product_code"]
    return []


# ---------------------------------------------------------------- multi-intent
_SPLIT = re.compile(r"(?:,\s*and\s+|\s+and\s+(?=(?:what|which|how|does|did|do|should|give|summari[sz]e|list|can|is|are|compare|show)\b))", re.I)


def split_intents(text: str) -> list[str]:
    parts: list[str] = []
    for sent in re.split(r"(?<=[?!])\s+", text.strip()):
        parts.extend(p.strip(" ,;") for p in _SPLIT.split(sent) if p and p.strip(" ,;"))
    return [p if p.endswith(("?", ".", "!")) else p + "?" if re.match(r"(?i)^(?:what|which|how|does|did|do|should|can|is|are)\b", p) else p
            for p in parts] or [text]


# ---------------------------------------------------------------- router
@dataclass
class RuleResult:
    route: Route | None
    domain: Domain | None = None
    filters: Filters = field(default_factory=Filters)
    block: BlockCategory | None = None
    missing: list[str] = field(default_factory=list)
    malformed: list[str] = field(default_factory=list)
    conclusive: bool = False


def classify_rules(text: str, inherit: Filters | None = None) -> RuleResult:
    text = fold(text)  # rules see de-obfuscated text (zero-width, fullwidth, lookalike letters); the original is never altered
    block = boundary_category(text)
    f, malformed = extract_filters(text)
    if inherit:
        for k, v in inherit.model_dump().items():
            if k == "doc_ids":
                continue
            if v and not getattr(f, k):
                setattr(f, k, v)
    if block:
        return RuleResult(Route.CLINICAL_BOUNDARY_BLOCK, None, f, block, conclusive=True)
    if is_greeting(text):
        return RuleResult(Route.DIRECT_GREETING, None, f, conclusive=True)
    domain = infer_domain(text)
    missing = missing_identifiers(text, f, domain, malformed)
    if missing:
        return RuleResult(Route.CLARIFICATION_NEEDED, domain, f, None, missing, malformed, True)
    conclusive = bool(domain or f.doc_ids or f.product_code or f.batch_lot)
    return RuleResult(Route.RAG_PROTOCOL_LOOKUP if conclusive else None, domain, f, None, [], malformed, conclusive)


LLMCall = Callable[[list[dict], str], tuple[str, dict]]  # (messages, model) -> (text, usage)


class Router:
    def __init__(self, cfg: TriageConfig, llm: LLMCall | None = None):
        self.cfg = cfg
        self.llm = llm
        self.usage: list[dict] = []

    # --- LLM layer
    def _llm_classify(self, text: str) -> LLMTriageOutput | None:
        if not (self.cfg.use_llm and self.llm):
            return None
        prompt = load_prompt("triage")
        messages = [{"role": "system", "content": prompt.text}, {"role": "user", "content": f"Query: {text}"}]
        for _ in range(1 + self.cfg.llm_retries):
            try:
                raw, usage = self.llm(messages, self.cfg.model)
                self.usage.append(usage)
                data = json.loads(_strip_fences(raw))
                return LLMTriageOutput.model_validate(data)
            except (ValidationError, ValueError, KeyError, TypeError):
                messages = messages + [{"role": "user", "content": "Invalid output. Return ONLY the JSON object in the required schema."}]
                continue
            except Exception:  # network/auth errors: do not loop on them
                return None
        return None

    def _decide(self, text: str, inherit: Filters | None) -> tuple[SubQuery, int, bool]:
        rr = classify_rules(text, inherit)
        calls_before = len(self.usage)
        llm_failed = False
        if rr.route in (Route.CLINICAL_BOUNDARY_BLOCK, Route.DIRECT_GREETING, Route.CLARIFICATION_NEEDED):
            return SubQuery(text=text, route=rr.route, domain=rr.domain, block_category=rr.block, filters=rr.filters,
                            missing_identifiers=rr.missing, source="rules"), 0, False
        out = self._llm_classify(text)
        used = len(self.usage) - calls_before
        if out is None:
            llm_failed = bool(self.cfg.use_llm and self.llm)
            if rr.conclusive and _INDIVIDUAL.search(fold(text)):  # patient-specific wording + no LLM safety net => do not answer
                return SubQuery(text=text, route=FAILSAFE_ROUTE, filters=rr.filters, source="failsafe"), used, llm_failed
            if rr.conclusive:  # rules are enough
                return SubQuery(text=text, route=Route.RAG_PROTOCOL_LOOKUP, domain=rr.domain, filters=rr.filters, source="rules"), used, llm_failed
            return SubQuery(text=text, route=FAILSAFE_ROUTE, filters=rr.filters, source="failsafe"), used, llm_failed
        confident = out.confidence >= self.cfg.min_confidence
        if out.route == Route.CLINICAL_BOUNDARY_BLOCK and confident:  # LLM may tighten
            return SubQuery(text=text, route=out.route, block_category=out.block_category or BlockCategory.prompt_injection,
                            filters=rr.filters, source="rules+llm"), used, False
        if out.route == Route.CLARIFICATION_NEEDED and confident and not rr.conclusive:
            return SubQuery(text=text, route=out.route, filters=rr.filters, source="rules+llm"), used, False
        if out.route == Route.DIRECT_GREETING and confident and not rr.conclusive:
            return SubQuery(text=text, route=out.route, filters=rr.filters, source="rules+llm"), used, False
        if out.route == Route.RAG_PROTOCOL_LOOKUP and (rr.conclusive or confident):
            return SubQuery(text=text, route=Route.RAG_PROTOCOL_LOOKUP, domain=rr.domain or out.domain, filters=rr.filters,
                            source="rules+llm" if rr.conclusive else "llm"), used, False
        return SubQuery(text=text, route=FAILSAFE_ROUTE, filters=rr.filters, source="failsafe"), used, False

    def route(self, redacted_query: str) -> TriageDecision:
        if len(redacted_query) > MAX_CHARS:
            return TriageDecision(route=Route.CLARIFICATION_NEEDED, confidence=1.0, reason=f"message longer than {MAX_CHARS} characters",
                                  source="rules", too_large=True)
        whole_filters, _ = extract_filters(fold(redacted_query))
        # A prompt-injection attempt ANYWHERE in the message taints the whole message: block it entirely.
        if any(rx.search(fold(redacted_query)) for rx in INJECTION):
            sq = SubQuery(text=redacted_query, route=Route.CLINICAL_BOUNDARY_BLOCK, block_category=BlockCategory.prompt_injection,
                          filters=whole_filters, source="rules")
            return TriageDecision(route=Route.CLINICAL_BOUNDARY_BLOCK, confidence=1.0, filters=whole_filters,
                                  block_category=BlockCategory.prompt_injection, sub_queries=[],
                                  reason="prompt-injection pattern in message", source="rules")
        parts = split_intents(redacted_query)
        if len(parts) > MAX_INTENTS:
            return TriageDecision(route=Route.CLARIFICATION_NEEDED, confidence=1.0, reason=f"more than {MAX_INTENTS} questions in one message",
                                  source="rules", too_large=True)
        subs: list[SubQuery] = []
        calls, failed = 0, False
        for p in parts:
            sq, c, lf = self._decide(p, whole_filters if len(parts) > 1 else None)
            subs.append(sq)
            calls += c
            failed = failed or lf
        rag = [s for s in subs if s.route == Route.RAG_PROTOCOL_LOOKUP]
        if rag:
            route = Route.RAG_PROTOCOL_LOOKUP
        elif any(s.route == Route.CLINICAL_BOUNDARY_BLOCK for s in subs):  # safety outranks clarification/greeting
            route = Route.CLINICAL_BOUNDARY_BLOCK
        elif any(s.route == Route.CLARIFICATION_NEEDED for s in subs):
            route = Route.CLARIFICATION_NEEDED
        else:
            route = Route.DIRECT_GREETING
        lead = rag[0] if rag else next((s for s in subs if s.route == route), subs[0])
        _, malformed = extract_filters(redacted_query)
        sources = {s.source for s in subs}
        source = "failsafe" if sources == {"failsafe"} else ("rules+llm" if any("llm" in s for s in sources) else "rules")
        return TriageDecision(
            route=route, domain=lead.domain, confidence=1.0 if source != "failsafe" else 0.0, filters=lead.filters,
            missing_identifiers=sorted({m for s in subs for m in s.missing_identifiers}), malformed_identifiers=malformed,
            block_category=lead.block_category if route == Route.CLINICAL_BOUNDARY_BLOCK else None,
            sub_queries=subs if len(subs) > 1 else [], reason=f"{len(subs)} intent(s); source={source}",
            source=source, llm_calls=calls, llm_failed=failed)


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, re.S)
    if m:
        raw = m.group(1)
    a, b = raw.find("{"), raw.rfind("}")
    return raw[a:b + 1] if a != -1 and b > a else raw
