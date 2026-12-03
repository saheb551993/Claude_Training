# PwC India Tax Compliance - Graph RAG (Steps 1-6, LangGraph)

Pipeline: **1 Data format > 2 Chunking > 3 Tokenization > 4 Embedding > 5 Indexing (knowledge graph) > 6 Vector DB (Chroma)**, orchestrated as a LangGraph `StateGraph` (`pipeline.py`). Chat answers use a CO-STAR system prompt with guardrails (`prompts.py`) and Sonnet 5.5 via OpenRouter. The sample corpus in `data/sample/` is illustrative, not legal advice.

## Setup
```bash
cd /home/labuser/Downloads/day3_Graph_RAG_2
source /home/labuser/venv/bin/activate        # env that already has torch/chromadb/streamlit
pip install -r requirements.txt               # adds langgraph, plotly, openai, python-dotenv
cp .env.example .env                           # then put your OpenRouter key in .env
```
`.env` holds `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` (default `anthropic/claude-sonnet-5.5`). Never commit it. Without a key, chat falls back to cited extractive answers.

## Run
```bash
streamlit run app.py          # opens http://localhost:8501
```

## Using the tabs
1. **Upload & Chat** - optionally upload PDF/TXT/MD/CSV/JSON (PAN/Aadhaar/GSTIN are redacted on load), tick "Include sample corpus", click **Run pipeline**. Then ask questions; answers cite `[file#chunk]`. Out-of-corpus or non-tax questions are refused.
2. **Sphere Graph** - nodes sit on a sphere (orange Document, blue Chunk, green Entity). Use the node-type, edge-type, individual-node and individual-edge selectors to show/hide live; drag to rotate. Nodes retrieved for your last answer get a black outline.
3. **Workflow** - the LangGraph DAG. Select/deselect nodes and edges (greyed when off). Tick "Apply my selection to the next run": unticking Tokenization or Indexing, or any edge touching them, bypasses that step. The required chain and the error-exit edges are locked. A banner shows what the next run will skip.
4. **Hyperparameters & KPIs** - sliders: `chunk_size`, `chunk_overlap`, `top_k`, `similarity_threshold`. After a run: KPIs = chunks/avg tokens, latency, graph nodes/edges (density, components), hit-rate@k. Change a slider and re-run to compare (history table below).

## Tests / CLI
```bash
python -m pytest -q tests       # 10 tests
python pipeline.py              # run Steps 1-6 on the sample data, print KPIs
```

## Troubleshooting
- First run takes a few seconds to load the BGE model (cached locally; works offline).
- Port busy: `streamlit run app.py --server.port 8502`.
- "LLM error" in a chat answer: check the key/credits; the extractive fallback is shown meanwhile.
- Rotate the OpenRouter key if it was ever shared in plain text.
