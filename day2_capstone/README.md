# Healthcare RAG & Multi-Agent App (synthetic data)

A deterministic, auditable 6-stage RAG application in Streamlit for **informational** synthesis of clinical protocols,
pharmacovigilance SOPs, batch records, medical-information responses and regulatory guidelines. It never diagnoses, recommends
treatment, judges causality or makes regulatory/batch-disposition decisions. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Run
Tested on **Python 3.14 only** (other versions unverified).
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build
pip install -r requirements.txt
streamlit run app.py
```
1. Sidebar: enter your **OpenRouter API key** (masked; kept only in the session) and press *Test connection*.
2. *Load synthetic corpus* -> *Build / Rebuild Index* (downloads `bge-small-en-v1.5` on first use, ~130 MB).
3. Ask questions in **Triage & Grounded Chat**. **X-Ray** shows each stage, **Code-Review & Debug** runs the audit + 17 injected
   failures, **Governance Audit Log** shows the hook log, hash-chain status and token/cost telemetry.

Greetings, boundary blocks and clarifications work without a key or an index. Retrieval-backed answers need both.

## Test
```bash
python -m pytest tests -q                    # everything (~1 min, includes real local models)
python -m pytest tests -q -m "not slow"      # fast subset (~10 s)
python -m review.run_audit                   # static audit against .claude/skills rules
```

## Safety design (short)
PHI is redacted locally before any external call | four deterministic routes, LLM can only tighten | answers cite retrieved chunks and
every number must be verbatim in them | disclaimer appended by code | abstain on weak evidence | audit record written before any answer
is shown (no audit, no answer) | temperature 0 where the model supports it. **Only Claude Sonnet 5.5 is permitted**, and it ignores `temperature`/`seed` on OpenRouter, so the UI says so.

## Docker
`Dockerfile` is provided but **was not built or run** (Docker was unavailable where it was written).
