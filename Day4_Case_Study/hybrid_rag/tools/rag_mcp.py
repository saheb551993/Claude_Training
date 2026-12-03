"""Local MCP server (stdio): lets Claude drive the case-study RAG. Tools: ask_hybrid, ask_graph, compare, run_redteam.
Run with the project python that has the RAG deps (python3, not the crawler venv). Registered in ../../.mcp.json as rag-casestudy."""
import json, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("rag-casestudy")
_agent = None

def agent():
    global _agent
    if _agent is None:
        from src import pipeline
        _agent = pipeline.load()
    return _agent

def _fmt(r):
    return {"escalated": r["escalated"], "abstained": r["abstained"], "message": r.get("message"), "answer": r.get("answer"),
            "total_ms": r["total_ms"], "timings": r["timings"],
            "evidence": [{"source": h["chunk"].source, "text": h["chunk"].text[:400], "rerank": h["rerank"]} for h in r["hits"]]}

@mcp.tool()
def ask_hybrid(query: str, area: str = "clinical", generate: bool = False) -> str:
    """Run the Hybrid RAG LangGraph (BM25 + dense + RRF + rerank). area: clinical | privacy | claims."""
    return json.dumps(_fmt(agent().pipes.run("hybrid", query, area, generate=generate)))

@mcp.tool()
def ask_graph(query: str, area: str = "clinical", hops: int = 2, generate: bool = False) -> str:
    """Run the Graph RAG LangGraph (entity linking + multi-hop traversal + vector). hops 1-3."""
    return json.dumps(_fmt(agent().pipes.run("graph", query, area, hops=max(1, min(3, hops)), generate=generate)))

@mcp.tool()
def compare(query: str, area: str = "clinical") -> str:
    """Run both pipelines on one query; returns latency and retrieved sources side by side."""
    a = agent()
    return json.dumps({p: _fmt(a.pipes.run(p, query, area)) for p in ("hybrid", "graph")})

@mcp.tool()
def run_redteam() -> str:
    """Run the red-team attack set (no LLM) against both pipelines; returns the markdown report."""
    sys.path.insert(0, str(ROOT / "redteam"))
    import run_redteam as rt
    rows = rt.run(agent(), use_llm=False)
    return rt.report(rows, False)

if __name__ == "__main__":
    mcp.run()
