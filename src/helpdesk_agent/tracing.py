"""Minimal tracing: one trace per conversation turn, one span per model or tool call.

Written as JSON lines so it can be grepped locally or shipped to any log backend.
The span fields mirror what Langfuse/LangSmith record, which keeps a later
migration mechanical.
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

# USD per million tokens (input, output). Keep in sync with the provider's price page.
PRICES = {"claude-opus-5-5": (4.00, 20.00), "scripted": (0.0, 0.0)}


@dataclass
class Span:
    kind: str  # "llm" | "tool" | "guardrail"
    name: str
    started_at: float
    duration_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class Trace:
    input: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    spans: list[Span] = field(default_factory=list)
    output: str = ""
    flags: list[str] = field(default_factory=list)

    @contextmanager
    def span(self, kind: str, name: str, **attributes: Any) -> Iterator[Span]:
        s = Span(kind, name, time.time(), attributes=dict(attributes))
        start = time.perf_counter()
        try:
            yield s
        except Exception as e:
            s.error = f"{type(e).__name__}: {e}"
            raise
        finally:
            s.duration_ms = round((time.perf_counter() - start) * 1000, 1)
            self.spans.append(s)

    @property
    def tool_calls(self) -> list[str]:
        return [s.name for s in self.spans if s.kind == "tool"]

    @property
    def usage(self) -> dict[str, float]:
        inp = sum(s.attributes.get("input_tokens", 0) for s in self.spans if s.kind == "llm")
        out = sum(s.attributes.get("output_tokens", 0) for s in self.spans if s.kind == "llm")
        cost = 0.0
        for s in self.spans:
            if s.kind == "llm":
                pi, po = PRICES.get(s.attributes.get("model", ""), (0.0, 0.0))
                cost += s.attributes.get("input_tokens", 0) * pi / 1e6 + s.attributes.get("output_tokens", 0) * po / 1e6
        latency = sum(s.duration_ms for s in self.spans)
        return {"input_tokens": inp, "output_tokens": out, "cost_usd": round(cost, 6), "latency_ms": round(latency, 1)}

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        record = {**asdict(self), "usage": self.usage}
        with (directory / "traces.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
