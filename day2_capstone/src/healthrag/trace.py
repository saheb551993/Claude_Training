"""StageTrace / PipelineTrace: every step returns a trace; the UI is a thin view over it.

Traces carry hashes, counts, IDs and (redacted) text only. Never keys, never raw PHI.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator


@dataclass
class StageTrace:
    name: str
    status: str = "ok"  # ok | degraded | skipped | blocked | error
    duration_ms: float = 0.0
    summary: dict[str, Any] = field(default_factory=dict)  # small, always shown
    data: dict[str, Any] = field(default_factory=dict)  # bulky payloads for the X-Ray tab
    notes: list[str] = field(default_factory=list)

    def note(self, msg: str) -> None:
        self.notes.append(msg)

    def degrade(self, msg: str) -> None:
        if self.status == "ok":
            self.status = "degraded"
        self.notes.append(msg)


@dataclass
class PipelineTrace:
    kind: str = "query"  # offline_build | query
    query_hash: str = ""
    config_hash: str = ""
    versions: dict[str, str] = field(default_factory=dict)
    stages: list[StageTrace] = field(default_factory=list)
    route: str = ""
    outcome: str = ""  # answered | abstained | blocked | clarification | greeting | error
    badges: list[str] = field(default_factory=list)

    def add(self, st: StageTrace) -> StageTrace:
        self.stages.append(st)
        return st

    def get(self, name: str) -> StageTrace | None:
        return next((s for s in self.stages if s.name == name), None)

    def timings_ms(self) -> dict[str, float]:
        return {s.name: round(s.duration_ms, 1) for s in self.stages}

    def total_ms(self) -> float:
        return round(sum(s.duration_ms for s in self.stages), 1)

    def to_dict(self) -> dict:
        return asdict(self)

    def deterministic_view(self) -> dict:
        """Trace content minus timings: identical across runs for identical inputs."""
        d = self.to_dict()
        for s in d["stages"]:
            s.pop("duration_ms", None)
        return d


@contextmanager
def stage(trace: PipelineTrace, name: str, **summary: Any) -> Iterator[StageTrace]:
    st = StageTrace(name=name, summary=dict(summary))
    t0 = time.perf_counter()
    try:
        yield st
    except Exception as exc:
        st.status = "error"
        st.note(f"{type(exc).__name__}")
        raise
    finally:
        st.duration_ms = (time.perf_counter() - t0) * 1000.0
        trace.add(st)
