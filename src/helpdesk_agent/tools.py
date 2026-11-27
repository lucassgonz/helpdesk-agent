"""The agent's tools, defined once and exposed two ways: to the Claude API and over MCP.

Arguments are Pydantic models, so the JSON schema the model sees and the
validation that runs before execution come from the same source.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, ValidationError

from .data import KnowledgeBase


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchDocsArgs(_Args):
    query: str = Field(min_length=2, max_length=200, description="What to look up, in a few keywords.")


class GetCustomerArgs(_Args):
    email: EmailStr = Field(description="The customer's account email.")


class CreateTicketArgs(_Args):
    email: EmailStr = Field(description="Email of an existing customer.")
    subject: str = Field(min_length=5, max_length=120, description="One-line summary of the problem.")
    priority: Literal["low", "normal", "high"] = Field(description="high only for outages, billing lockouts or security issues.")


class ToolError(Exception):
    """A failure the model should see and can react to (bad input, not found...)."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[_Args]
    run: Callable[[Any], str]
    writes: bool = False

    def schema(self) -> dict[str, Any]:
        schema = self.args.model_json_schema()
        schema.pop("title", None)
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": schema,
            "strict": True,
        }


class Toolbox:
    def __init__(self, db: sqlite3.Connection, kb: KnowledgeBase):
        self.db, self.kb = db, kb
        self.tools = {
            t.name: t
            for t in [
                Tool(
                    "search_docs",
                    "Search the product help center (plans, billing, refunds, integrations, security). "
                    "Use it before answering any product question; answer only from what it returns.",
                    SearchDocsArgs,
                    self._search_docs,
                ),
                Tool(
                    "get_customer",
                    "Look up a customer's plan, account status and monthly revenue by email.",
                    GetCustomerArgs,
                    self._get_customer,
                ),
                Tool(
                    "create_ticket",
                    "Open a ticket for the human support team. Use only when the issue needs a person "
                    "(refund request, bug, account locked) and after confirming the customer exists.",
                    CreateTicketArgs,
                    self._create_ticket,
                    writes=True,
                ),
            ]
        }

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self.tools.values()]

    def call(self, name: str, raw_args: dict[str, Any]) -> str:
        tool = self.tools.get(name)
        if tool is None:
            raise ToolError(f"unknown tool {name!r}")
        try:
            args = tool.args.model_validate(raw_args)
        except ValidationError as e:
            raise ToolError(f"invalid arguments: {e.errors(include_url=False)}") from e
        return tool.run(args)

    def _search_docs(self, args: SearchDocsArgs) -> str:
        hits = self.kb.search(args.query)
        if not hits:
            return "No matching articles."
        return "\n\n".join(f"[{c.source} > {c.heading}] {c.text}" for c, _ in hits)

    def _get_customer(self, args: GetCustomerArgs) -> str:
        row = self.db.execute("SELECT * FROM customers WHERE email = ?", (str(args.email).lower(),)).fetchone()
        if row is None:
            raise ToolError(f"no customer with email {args.email}")
        return f"name={row['name']}; company={row['company']}; plan={row['plan']}; status={row['status']}; mrr_brl={row['mrr']}"

    def _create_ticket(self, args: CreateTicketArgs) -> str:
        exists = self.db.execute("SELECT 1 FROM customers WHERE email = ?", (str(args.email).lower(),)).fetchone()
        if not exists:
            raise ToolError("tickets can only be opened for existing customers; look the customer up first")
        cur = self.db.execute(
            "INSERT INTO tickets (email, subject, priority) VALUES (?, ?, ?)",
            (str(args.email).lower(), args.subject, args.priority),
        )
        self.db.commit()
        return f"ticket #{cur.lastrowid} created with priority {args.priority}"
