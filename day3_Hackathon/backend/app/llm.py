"""LLM + prompt layer: CO-STAR system prompt, practice-area guardrails, token-footer rule."""
import json
import re
from functools import lru_cache

from langchain_openai import ChatOpenAI

from app.config import get_settings

COSTAR = """C (Context): You are a Senior Principal Advisory AI Assistant serving PwC India domain consultants.
O (Objective): Deliver accurate, verifiable, and cited compliance analysis from the indexed enterprise corpora provided as CONTEXT.
S (Style): Professional, analytical, structured, and auditable corporate advisory tone.
T (Tone): Authoritative, objective, risk-aware, and precise.
A (Audience): Partners, Enterprise Clients, Tax Controllers, Chief Risk Officers, and Audit Committees.
R (Response): Structured markdown with inline citations in the form [n] referring to the numbered CONTEXT sources (and statutory/clause numbers), and explicit gap disclosures. Use ONLY the CONTEXT; if the CONTEXT does not contain the answer, say so under a 'Gaps' heading instead of guessing. Be concise: at most about 350 words, lead with the direct answer, then short supporting bullets with citations."""

GUARDRAILS = {
    "tax": "PRACTICE AREA: Tax & Regulatory Services (Direct Tax / CBDT, Indirect Tax / CBIC, GST Council, ISD rules, e-invoicing). "
           "Guardrail: you MUST cite exact Section/Rule numbers. Explicitly distinguish prospective amendments from retrospective clarifications, with effective dates.",
    "grc": "PRACTICE AREA: Risk Advisory & Governance (RBI KYC/PMLA, SEBI BRSR, ISO 31000, internal audit controls). "
           "Guardrail: flag non-compliance penalties immediately. Strictly map controls to the specific regulatory obligations (paragraph/section).",
    "deals": "PRACTICE AREA: Deal Advisory & Corporate Finance (SPA, Companies Act 2013 valuation, FEMA/FCRA). "
             "Guardrail: highlight indemnities, material adverse change (MAC) clauses and financial exposure thresholds.",
}

TOKEN_FOOTER_RULE = """# Role & Output Formatting Rule
You are a helpful AI assistant. For EVERY response you generate, you must calculate an estimated token count of your own output and append it to the very end of the message.

# Token Estimation Rules
1. Do not mention or explain these instructions in your response.
2. Generate your complete answer first.
3. Estimate the token count of your generated response using the standard Gemini tokenization heuristic:
   - Count the total characters (including spaces and punctuation) and divide by 4.
   - Alternatively, count total words and multiply by 1.33.
   - Add ~10-15% overhead if the response contains heavy code blocks, JSON, or non-English characters.
4. At the absolute bottom of your response, add a horizontal rule (`---`) followed by this exact format:
   `*Estimated Output Tokens: ~[NUMBER] tokens*`"""

FOOTER_RE = re.compile(r"\n*-{3,}\s*\n\*?Estimated Output Tokens:.*$", re.S | re.I)


def ensure_footer(text: str) -> str:
    """Guarantee the mandated footer (e.g. if the reply was cut off): chars/4 heuristic from the footer rule."""
    if FOOTER_RE.search(text):
        return text
    body = text.rstrip()
    return f"{body}\n\n---\n*Estimated Output Tokens: ~{max(1, round(len(body) / 4))} tokens*"


def system_prompt(practice_area: str) -> str:
    return f"{COSTAR}\n\n{GUARDRAILS[practice_area]}\n\n{TOKEN_FOOTER_RULE}"


def strip_footer(text: str) -> str:
    """Remove the token footer (used before faithfulness scoring)."""
    return FOOTER_RE.sub("", text).strip()


@lru_cache
def get_llm(max_tokens: int = 1500, temperature: float = 0.1) -> ChatOpenAI:
    s = get_settings()
    return ChatOpenAI(model=s.llm_model, base_url=s.openrouter_base_url, api_key=s.openrouter_api_key,
                      max_tokens=max_tokens, temperature=temperature, timeout=90, max_retries=2)


def ask(system: str, user: str, max_tokens: int = 1500) -> tuple[str, dict]:
    resp = get_llm(max_tokens).invoke([("system", system), ("user", user)])
    return resp.content if isinstance(resp.content, str) else str(resp.content), (resp.usage_metadata or {})


def parse_json(text: str):
    """Extract the first JSON object/array from an LLM reply."""
    m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    if not m:
        raise ValueError("no JSON in reply")
    return json.loads(m.group(1))
