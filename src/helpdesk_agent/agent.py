"""The agent loop.

It is a hand-written loop over the Messages API rather than the SDK's tool runner
because the point of this project is what happens *between* model calls:
guardrails before and after, validation before each tool runs, a hard step limit,
and a span for every call.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .guardrails import INJECTION_REPLY, check_input, check_output, redact_pii
from .llm import LLM
from .tools import Toolbox, ToolError
from .tracing import Trace

SYSTEM_PROMPT = """You are the support assistant for a B2B SaaS product used by Brazilian companies.

How to work:
- For any question about plans, billing, refunds, integrations or security, call search_docs first and answer only from what it returns. If the articles do not cover it, say you do not know and offer to open a ticket.
- When the user gives an email, call get_customer before discussing their account.
- Open a ticket with create_ticket only when a person must act (refund request, bug, locked account), and say the ticket number in your reply.
- Never ask for passwords, full card numbers or CPF. If the user shares them, do not repeat them.
- Reply in the user's language, in at most five short sentences."""

MAX_STEPS = 8


@dataclass
class AgentReply:
    text: str
    trace: Trace


class Agent:
    def __init__(self, llm: LLM, toolbox: Toolbox, trace_dir: Path | None = None):
        self.llm, self.toolbox, self.trace_dir = llm, toolbox, trace_dir

    def run(self, user_message: str) -> AgentReply:
        guard = check_input(user_message)
        trace = Trace(input=guard.text, flags=list(guard.flags))
        try:
            if guard.blocked:
                trace.output = INJECTION_REPLY
                return AgentReply(INJECTION_REPLY, trace)
            trace.output = self._loop(guard.text, trace)
            return AgentReply(trace.output, trace)
        finally:
            if self.trace_dir:
                trace.write(self.trace_dir)

    def _loop(self, text: str, trace: Trace) -> str:
        messages: list[dict[str, Any]] = [{"role": "user", "content": text}]
        tools = self.toolbox.schemas()

        for step in range(MAX_STEPS):
            with trace.span("llm", self.llm.model, model=self.llm.model, step=step) as span:
                response = self.llm.create(system=SYSTEM_PROMPT, messages=messages, tools=tools)
                span.attributes.update(
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    stop_reason=response.stop_reason,
                )

            if response.stop_reason == "refusal":
                trace.flags.append("model_refusal")
                return "Sorry, I can't help with that request. A member of our team can, if you open a ticket."
            if response.stop_reason == "pause_turn":
                messages.append({"role": "assistant", "content": response.content})
                continue

            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason != "tool_use" or not tool_uses:
                answer = " ".join(b.text for b in response.content if b.type == "text").strip()
                out = check_output(answer)
                trace.flags.extend(f"output_{f}" for f in out.flags)
                return out.text

            messages.append({"role": "assistant", "content": response.content})
            results = [self._run_tool(b, trace) for b in tool_uses]
            # All results go back in one user message, which keeps parallel tool calls working.
            messages.append({"role": "user", "content": results})

        trace.flags.append("max_steps")
        return "I could not finish this request automatically. I've noted it for our support team."

    def _run_tool(self, block: Any, trace: Trace) -> dict[str, Any]:
        with trace.span("tool", block.name, args=block.input) as span:
            try:
                content = self.toolbox.call(block.name, dict(block.input))
                is_error = False
            except ToolError as e:
                # Errors go back to the model as tool results so it can correct itself.
                content, is_error = f"Error: {e}", True
                span.error = str(e)
            # Tool output is untrusted too: scrub PII before it reaches the model or the trace.
            content = redact_pii(content).text
            span.attributes["result_preview"] = content[:200]
        return {"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error}
