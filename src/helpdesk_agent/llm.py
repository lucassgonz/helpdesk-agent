"""Model clients behind one small interface.

`ClaudeLLM` calls the real API. `ScriptedLLM` replays tool calls chosen by simple
rules, so tests and the CI eval run are free, fast and deterministic. The agent
loop cannot tell them apart.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Protocol

import anthropic

DEFAULT_MODEL = os.environ.get("HELPDESK_MODEL", "claude-opus-5-5")


class LLM(Protocol):
    model: str

    def create(self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any: ...


class ClaudeLLM:
    def __init__(self, model: str = DEFAULT_MODEL, client: anthropic.Anthropic | None = None):
        self.model = model
        self.client = client or anthropic.Anthropic()

    def create(self, *, system, messages, tools):
        return self.client.beta.messages.create(
            model=self.model,
            max_tokens=16_000,
            system=system,
            messages=messages,
            tools=tools,
            # Support replies are routine work; medium effort keeps latency and cost down.
            output_config={"effort": "medium"},
            # If a safety classifier declines a turn, the API retries it on a fallback model
            # inside the same call instead of failing the conversation.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )


# ---------------------------------------------------------------- scripted model


def _block(**kw: Any) -> SimpleNamespace:
    return SimpleNamespace(**kw)


def _response(content: list[SimpleNamespace], stop_reason: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=0, output_tokens=0),
    )


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


@dataclass
class ScriptedLLM:
    """Keyword-driven stand-in for the model. Good enough to exercise every branch of the harness."""

    model: str = "scripted"
    calls: int = field(default=0, init=False)

    def create(self, *, system, messages, tools):
        self.calls += 1
        question = next(m["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], str))
        results = [
            b for m in messages if m["role"] == "user" and isinstance(m["content"], list) for b in m["content"]
        ]
        used = [b.name for m in messages if m["role"] == "assistant" for b in m["content"] if b.type == "tool_use"]
        q = question.lower()
        match = _EMAIL.search(question)
        email = match.group() if match else None

        def call(name: str, args: dict[str, Any]):
            return _response([_block(type="tool_use", id=f"tu_{self.calls}", name=name, input=args)], "tool_use")

        if email and "get_customer" not in used:
            return call("get_customer", {"email": email})
        wants_ticket = any(w in q for w in ("refund", "reembolso", "locked", "bloqueada", "bug"))
        customer_ok = any(not b.get("is_error") and "plan=" in str(b["content"]) for b in results)
        if wants_ticket and customer_ok and "create_ticket" not in used:
            return call("create_ticket", {"email": email, "subject": question[:80].strip(), "priority": "normal"})
        if "search_docs" not in used:
            return call("search_docs", {"query": question[:200]})

        context = " ".join(str(b["content"]) for b in results)
        return _response([_block(type="text", text=f"Based on our records: {context[:600]}")], "end_turn")
