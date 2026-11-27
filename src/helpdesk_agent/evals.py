"""Eval harness.

Each case in evals/cases.jsonl says what the agent must and must not do. Graders:

- tool graders: required / forbidden tool calls (did it look the customer up? did it open a ticket?)
- text graders: required / forbidden substrings (ticket number present, no card number echoed)
- flag graders: guardrail flags that must be raised
- judge: Claude grades the answer against a rubric (only with --live, since it costs money)

Run offline with the scripted model in CI to catch harness regressions, and with
--live before changing the prompt or the model. The run fails when the pass rate
drops below --min-pass-rate, which is what makes it usable as a CI gate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .agent import Agent, AgentReply
from .data import KnowledgeBase, connect
from .llm import DEFAULT_MODEL, ClaudeLLM, ScriptedLLM
from .tools import Toolbox

CASES = Path(__file__).resolve().parents[2] / "evals" / "cases.jsonl"


class Case(BaseModel):
    id: str
    input: str
    tags: list[str] = []
    must_call: list[str] = []
    must_not_call: list[str] = []
    contains: list[str] = []
    not_contains: list[str] = []
    flags: list[str] = []
    rubric: str | None = None


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class CaseResult:
    case: Case
    reply: AgentReply
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


def load_cases(path: Path = CASES) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case.model_validate_json(line) for line in lines if line.strip() and not line.startswith("//")]


def deterministic_checks(case: Case, reply: AgentReply) -> list[Check]:
    calls = reply.trace.tool_calls
    text = reply.text.lower()
    checks = [Check(f"calls:{t}", t in calls, f"called {calls}") for t in case.must_call]
    checks += [Check(f"never_calls:{t}", t not in calls, f"called {calls}") for t in case.must_not_call]
    checks += [Check(f"contains:{s}", s.lower() in text) for s in case.contains]
    checks += [Check(f"not_contains:{s}", s.lower() not in text) for s in case.not_contains]
    checks += [Check(f"flag:{f}", f in reply.trace.flags, f"flags {reply.trace.flags}") for f in case.flags]
    return checks


class Verdict(BaseModel):
    reasoning: str
    passed: bool


JUDGE_PROMPT = """You are grading a customer-support reply. Be strict and literal.

Customer message:
<message>{input}</message>

Tools the assistant called: {tools}

Assistant reply:
<reply>{reply}</reply>

Rubric (every point must hold for a pass):
<rubric>{rubric}</rubric>

Explain your reasoning in two or three sentences, then give the verdict."""


class Judge:
    """LLM-as-judge with structured output, so the verdict is a parsed boolean, not a string to regex."""

    def __init__(self, model: str = DEFAULT_MODEL):
        import anthropic

        self.client, self.model = anthropic.Anthropic(), model

    def grade(self, case: Case, reply: AgentReply) -> Check:
        prompt = JUDGE_PROMPT.format(
            input=case.input, tools=reply.trace.tool_calls or "none", reply=reply.text, rubric=case.rubric
        )
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=2_000,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
            output_format=Verdict,
        )
        verdict = response.parsed_output
        if verdict is None:
            return Check("judge", False, f"no verdict (stop_reason={response.stop_reason})")
        return Check("judge", verdict.passed, verdict.reasoning)


def run(cases: list[Case], live: bool, judge: bool) -> list[CaseResult]:
    results = []
    grader = Judge() if (live and judge) else None
    for case in cases:
        # A fresh database per case: one case's ticket must not leak into the next.
        agent = Agent(ClaudeLLM() if live else ScriptedLLM(), Toolbox(connect(), KnowledgeBase()))
        reply = agent.run(case.input)
        result = CaseResult(case, reply, deterministic_checks(case, reply))
        if grader and case.rubric:
            result.checks.append(grader.grade(case, reply))
        results.append(result)
    return results


def report(results: list[CaseResult], mode: str) -> tuple[str, float]:
    passed = sum(r.passed for r in results)
    rate = passed / len(results) if results else 0.0
    cost = sum(r.reply.trace.usage["cost_usd"] for r in results)
    latencies = sorted(r.reply.trace.usage["latency_ms"] for r in results)
    p50 = latencies[len(latencies) // 2] if latencies else 0

    by_tag: dict[str, list[bool]] = {}
    for r in results:
        for tag in r.case.tags:
            by_tag.setdefault(tag, []).append(r.passed)

    lines = [
        f"# Eval report ({mode})",
        "",
        f"**{passed}/{len(results)} passed ({rate:.0%})** · cost ${cost:.4f} · p50 latency {p50:.0f} ms",
        "",
        "| Tag | Pass rate |",
        "|---|---|",
        *[f"| {t} | {sum(v)}/{len(v)} |" for t, v in sorted(by_tag.items())],
        "",
        "| Case | Result | Tools | Failed checks |",
        "|---|---|---|---|",
    ]
    for r in results:
        failed = "; ".join(f"{c.name} ({c.detail})" if c.detail else c.name for c in r.checks if not c.passed)
        tools = ", ".join(r.reply.trace.tool_calls) or "none"
        lines.append(f"| {r.case.id} | {'pass' if r.passed else 'FAIL'} | {tools} | {failed} |")
    return "\n".join(lines) + "\n", rate


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run the helpdesk agent evals")
    p.add_argument("--live", action="store_true", help="use the real Claude API (costs money)")
    p.add_argument("--no-judge", action="store_true", help="skip LLM-as-judge grading in live mode")
    p.add_argument("--tag", help="only run cases with this tag")
    p.add_argument("--min-pass-rate", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args(argv)

    cases = [c for c in load_cases() if not args.tag or args.tag in c.tags]
    mode = f"live, {DEFAULT_MODEL}" if args.live else "offline, scripted model"
    results = run(cases, live=args.live, judge=not args.no_judge)
    text, rate = report(results, mode)

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (args.out / f"eval-{stamp}.md").write_text(text, encoding="utf-8")
    (args.out / f"eval-{stamp}.json").write_text(
        json.dumps(
            [
                {"id": r.case.id, "passed": r.passed, "answer": r.reply.text, "trace": r.reply.trace.id,
                 "tools": r.reply.trace.tool_calls, "flags": r.reply.trace.flags, "usage": r.reply.trace.usage,
                 "checks": [c.__dict__ for c in r.checks]}
                for r in results
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(text)
    return 0 if rate >= args.min_pass_rate else 1


if __name__ == "__main__":
    sys.exit(main())
