"""HTTP entry point: `uvicorn helpdesk_agent.api:create_app --factory`."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .agent import Agent
from .data import KnowledgeBase, connect
from .llm import ClaudeLLM, ScriptedLLM
from .tools import Toolbox


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8_000)


class ChatResponse(BaseModel):
    answer: str
    trace_id: str
    tools_used: list[str]
    flags: list[str]
    usage: dict[str, float]


def create_app(agent: Agent | None = None) -> FastAPI:
    if agent is None:
        llm = ScriptedLLM() if os.environ.get("HELPDESK_LLM") == "scripted" else ClaudeLLM()
        toolbox = Toolbox(connect(os.environ.get("HELPDESK_DB", "helpdesk.db")), KnowledgeBase())
        agent = Agent(llm, toolbox, trace_dir=Path("traces"))

    app = FastAPI(title="Helpdesk agent")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        reply = agent.run(req.message)
        t = reply.trace
        return ChatResponse(answer=reply.text, trace_id=t.id, tools_used=t.tool_calls, flags=t.flags, usage=t.usage)

    return app

