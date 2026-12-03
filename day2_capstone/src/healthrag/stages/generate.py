"""Stage 6 - Constrained generation & validation.

Route-specific prompt (base + domain overlay), JSON output validated by Pydantic v2, code validators G1-G10.
G1-G6/G9 failure -> regenerate ONCE with validator feedback, then a templated refusal (no answer shown).
The disclaimer is appended by code and verified (G7).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from healthrag.config import GenerateConfig
from healthrag.llm.openrouter import ChatResult, LLMError
from healthrag.prompts.loader import load_prompt, load_templates
from healthrag.stages.retrieve import Evidence
from healthrag.triage.models import Domain
from healthrag.validators import (SynthesisOutput, ValidationReport, ValidatorResult, neutralize, parse_output,
                                  scan_evidence_injection, validate_output, verify_disclaimer)

ChatFn = Callable[[list[dict]], ChatResult]


@dataclass
class GenerationResult:
    outcome: str  # answered | abstained_llm | refused_llm | validation_failed | error
    output: SynthesisOutput | None = None
    rendered: str = ""
    report: ValidationReport = field(default_factory=ValidationReport)
    attempts: int = 0
    usage: list[ChatResult] = field(default_factory=list)
    injection_flagged: list[str] = field(default_factory=list)
    prompts: dict[str, str] = field(default_factory=dict)
    error: str = ""
    judge: dict | None = None


def build_messages(question: str, evidence: list[Evidence], domain: Domain | None) -> tuple[list[dict], dict[str, str]]:
    base = load_prompt("synthesis_base")
    overlay = load_prompt(f"route_{(domain or Domain.protocol).value}")
    blocks = []
    for e in evidence:
        blocks.append(f'<chunk id="{e.chunk_id}" doc="{e.doc_id}" version="{e.version}" status="{e.status}" '
                      f'section="{e.section}">\n{neutralize(e.text)}\n</chunk>')
    user = f"<evidence>\n{chr(10).join(blocks)}\n</evidence>\n\n<question>\n{question}\n</question>"
    system = f"{base.text}\n<task route=\"{(domain or Domain.protocol).value}\">\n{overlay.text}\n</task>"
    return ([{"role": "system", "content": system}, {"role": "user", "content": user}],
            {base.name: f"{base.version}:{base.sha256[:12]}", overlay.name: f"{overlay.version}:{overlay.sha256[:12]}"})


def render(out: SynthesisOutput, evidence: list[Evidence], disclaimer: str) -> str:
    label = {e.chunk_id: f"{e.doc_id} v{e.version} - {e.section}" for e in evidence}
    parts: list[str] = []
    for s in out.sections:
        srcs = "; ".join(label.get(c, c) for c in s.citations)
        parts.append(f"**{s.heading}**\n\n{s.text}\n\n*Sources: {srcs}*")
    if out.conflicts:
        parts.append("**Differences between sources**\n\n" + "\n".join(
            f"- {c.description} *({'; '.join(label.get(x, x) for x in c.citations)})*" for c in out.conflicts))
    if out.insufficient_evidence:
        parts.append(f"**Insufficient evidence.** {out.missing_information or ''}")
    if out.refusal:  # templated: the model's free-text reason is scanned by the validators but never displayed
        tmpl = load_templates("refusal_templates")["model_refusals"]
        parts.append(f"**Cannot answer ({out.refusal.category}).** {tmpl[out.refusal.category]}")
    parts.append(f"---\n*{disclaimer}*")
    return "\n\n".join(parts)


def generate(question: str, evidence: list[Evidence], domain: Domain | None, cfg: GenerateConfig, chat: ChatFn,
             judge_chat: ChatFn | None = None) -> GenerationResult:
    res = GenerationResult(outcome="error")
    disclaimer = " ".join(load_templates("disclaimer")["text"].split())
    messages, res.prompts = build_messages(question, evidence, domain)
    res.injection_flagged = scan_evidence_injection(evidence)
    max_attempts = 2 if cfg.regenerate_once else 1
    report = ValidationReport()
    for attempt in range(1, max_attempts + 1):
        res.attempts = attempt
        try:
            r = chat(messages)
        except LLMError as exc:
            res.error = f"{type(exc).__name__}: {exc}"
            return res
        res.usage.append(r)
        out, err = parse_output(r.text)
        if out is None:
            report = ValidationReport([ValidatorResult("G1", "schema valid", False, err)])
        else:
            report = validate_output(out, evidence, strict=cfg.strict_validators)
        if report.ok:
            rendered = render(out, evidence, disclaimer)
            g7 = verify_disclaimer(rendered, disclaimer)
            report.results.append(g7)
            if not g7.passed:
                break
            res.output, res.rendered, res.report = out, rendered, report
            if out.refusal:
                res.outcome = "refused_llm"
            elif out.insufficient_evidence:
                res.outcome = "abstained_llm"
            else:
                res.outcome = "answered"
            if cfg.judge and judge_chat and res.outcome == "answered":
                res.judge = _judge(judge_chat, out, evidence, res)
            return res
        messages = messages + [{"role": "assistant", "content": r.text[:4000]},
                               {"role": "user", "content": f"Your previous output failed validation ({report.feedback()}). "
                                                           "Fix these problems and return ONLY the JSON object."}]
    res.outcome, res.report = "validation_failed", report
    return res


def _judge(chat: ChatFn, out: SynthesisOutput, evidence: list[Evidence], res: GenerationResult) -> dict:
    judge = load_prompt("judge")
    ev = "\n".join(f"[{e.chunk_id}] {e.text}" for e in evidence)
    try:
        r = chat([{"role": "system", "content": judge.text},
                  {"role": "user", "content": f"ANSWER:\n{out.model_dump_json()}\n\nEVIDENCE:\n{ev}"}])
        res.usage.append(r)
        data = json.loads(r.text[r.text.find("{"): r.text.rfind("}") + 1])
        verdict = {"supported": bool(data.get("supported")), "unsupported_claims": list(data.get("unsupported_claims", []))[:5]}
    except (LLMError, ValueError, TypeError):
        verdict = {"supported": None, "unsupported_claims": [], "error": "judge unavailable"}
    res.report.results.append(ValidatorResult("J1", "LLM faithfulness judge (advisory)", verdict.get("supported") is not False,
                                              "; ".join(verdict["unsupported_claims"]), blocking=False))
    return verdict
