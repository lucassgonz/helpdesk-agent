"""Exposes the same toolbox over the Model Context Protocol.

Any MCP client (Claude Desktop, Claude Code, an IDE agent) can then search the
help center, look up customers and open tickets, with the same validation the
in-house agent gets. Run with `helpdesk-mcp` (stdio).
"""

from __future__ import annotations

import os
from typing import Literal

from mcp.server.mcpserver import MCPServer

from .data import KnowledgeBase, connect
from .tools import Toolbox


def build_server(toolbox: Toolbox) -> MCPServer:
    server = MCPServer(
        "helpdesk",
        instructions="Support tools for the helpdesk: search the help center, look up customers, open tickets.",
    )

    @server.tool(description=toolbox.tools["search_docs"].description)
    def search_docs(query: str) -> str:
        return toolbox.call("search_docs", {"query": query})

    @server.tool(description=toolbox.tools["get_customer"].description)
    def get_customer(email: str) -> str:
        return toolbox.call("get_customer", {"email": email})

    @server.tool(description=toolbox.tools["create_ticket"].description)
    def create_ticket(email: str, subject: str, priority: Literal["low", "normal", "high"]) -> str:
        return toolbox.call("create_ticket", {"email": email, "subject": subject, "priority": priority})

    return server


def main() -> None:
    toolbox = Toolbox(connect(os.environ.get("HELPDESK_DB", "helpdesk.db")), KnowledgeBase())
    build_server(toolbox).run("stdio")


if __name__ == "__main__":
    main()
