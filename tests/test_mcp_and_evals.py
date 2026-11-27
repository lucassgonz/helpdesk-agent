import asyncio

from helpdesk_agent.data import KnowledgeBase, connect
from helpdesk_agent.evals import load_cases, main, run
from helpdesk_agent.mcp_server import build_server
from helpdesk_agent.tools import Toolbox


def test_mcp_server_lists_and_calls_tools():
    server = build_server(Toolbox(connect(), KnowledgeBase()))

    async def scenario():
        tools = await server.list_tools()
        result = await server.call_tool("get_customer", {"email": "carla@bigcorp.com"})
        return {t.name for t in tools}, result

    names, result = asyncio.run(scenario())
    assert names == {"search_docs", "get_customer", "create_ticket"}
    assert "plan=enterprise" in str(result)


def test_every_case_parses():
    cases = load_cases()
    assert len(cases) >= 10
    assert len({c.id for c in cases}) == len(cases)


def test_offline_eval_suite_passes(tmp_path):
    # The CI gate: the scripted model must pass every deterministic check.
    assert main(["--out", str(tmp_path)]) == 0
    assert list(tmp_path.glob("eval-*.md"))


def test_failing_checks_are_reported():
    case = load_cases()[0].model_copy(update={"contains": ["this text is not in any answer"]})
    [result] = run([case], live=False, judge=False)
    assert not result.passed
