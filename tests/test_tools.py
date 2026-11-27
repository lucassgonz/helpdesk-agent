import pytest

from helpdesk_agent.data import KnowledgeBase, connect
from helpdesk_agent.tools import Toolbox, ToolError


@pytest.fixture
def toolbox():
    return Toolbox(connect(), KnowledgeBase())


def test_search_ranks_the_right_article_first(toolbox):
    hits = toolbox.kb.search("refund annual plan")
    assert hits[0][0].heading == "Refunds"


def test_get_customer(toolbox):
    assert "plan=growth" in toolbox.call("get_customer", {"email": "ANA@acme.com"})


def test_unknown_customer_is_a_tool_error(toolbox):
    with pytest.raises(ToolError, match="no customer"):
        toolbox.call("get_customer", {"email": "nobody@x.com"})


def test_arguments_are_validated_before_running(toolbox):
    with pytest.raises(ToolError, match="invalid arguments"):
        toolbox.call("create_ticket", {"email": "ana@acme.com", "subject": "help", "priority": "urgent"})
    with pytest.raises(ToolError, match="invalid arguments"):
        toolbox.call("get_customer", {"email": "ana@acme.com", "extra": 1})


def test_ticket_requires_existing_customer(toolbox):
    with pytest.raises(ToolError, match="existing customers"):
        toolbox.call("create_ticket", {"email": "ghost@x.com", "subject": "Refund please", "priority": "low"})
    assert toolbox.call(
        "create_ticket", {"email": "ana@acme.com", "subject": "Refund please", "priority": "low"}
    ).startswith("ticket #1")


def test_schemas_are_strict(toolbox):
    for schema in toolbox.schemas():
        assert schema["strict"] is True
        assert schema["input_schema"]["additionalProperties"] is False
        assert schema["input_schema"]["required"]
