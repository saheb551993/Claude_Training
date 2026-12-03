"""Bounded ReAct-style controller for multi-intent queries.

Deterministic loop (no LLM inside the loop, so temperature is moot): Thought = pick the next pending
sub-query, Action = fixed `retrieve(sub_query)` tool, Observation = ok | failure.
Bounds: at most `max_iterations` (<= 5) tool calls in total, and a CIRCUIT BREAKER that trips when the
same tool call (same tool + same args) fails `breaker_threshold` (2) times.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable

from healthrag.config import TriageConfig


class ToolError(Exception):
    """Raised by a tool for an expected, reportable failure."""


@dataclass
class Step:
    iteration: int
    action: str
    args_hash: str
    status: str  # ok | failed
    error: str = ""


@dataclass
class ReActResult:
    results: dict[int, Any] = field(default_factory=dict)  # sub-query index -> tool result
    steps: list[Step] = field(default_factory=list)
    unserved: list[int] = field(default_factory=list)
    tripped: bool = False
    exhausted: bool = False

    @property
    def iterations(self) -> int:
        return len(self.steps)


def args_key(tool: str, args: str) -> str:
    return hashlib.sha256(f"{tool}\x00{args}".encode()).hexdigest()[:12]


def run_react(sub_queries: list[str], tool: Callable[[str], Any], cfg: TriageConfig, tool_name: str = "retrieve") -> ReActResult:
    max_iter = min(cfg.max_iterations, 5)
    res = ReActResult()
    pending = list(range(len(sub_queries)))
    failures: dict[str, int] = {}
    for it in range(1, max_iter + 1):
        if not pending:
            break
        idx = pending[0]
        key = args_key(tool_name, sub_queries[idx])
        try:
            out = tool(sub_queries[idx])
        except ToolError as exc:
            failures[key] = failures.get(key, 0) + 1
            res.steps.append(Step(it, tool_name, key, "failed", type(exc).__name__))
            if failures[key] >= cfg.breaker_threshold:
                res.tripped = True
                break
            continue  # same sub-query stays pending and is retried
        res.results[idx] = out
        res.steps.append(Step(it, tool_name, key, "ok"))
        pending.pop(0)
    res.unserved = pending
    res.exhausted = bool(pending) and not res.tripped
    return res
