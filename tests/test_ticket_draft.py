import json

import pytest

from src.llm import ModelCallFailed
from src.schemas import BriefTheme, Citation, NotApprovedError, Severity, Theme, TicketStatus
from src.ticket_draft import draft_ticket, edit_ticket, to_json, to_markdown

SOURCES = {"A": "I was charged twice", "B": "الدفع اتخصم مرتين"}
PROPOSAL = {
    "title": "Customers are charged twice",
    "impact": "People lose money until it is returned.",
    "acceptance_criteria": ["One order creates one charge", "Duplicate charges are returned"],
}


@pytest.fixture
def theme():
    return BriefTheme(
        rank=1,
        theme=Theme.PAYMENTS,
        summary="Double charges.",
        frequency=7,
        unique_issues=2,
        severity_counts={Severity.LOW: 0, Severity.MEDIUM: 4, Severity.HIGH: 3, Severity.CRITICAL: 0},
        priority_score=17,
        citations=[Citation(source_id=i, quote=q, verified=True) for i, q in SOURCES.items()],
        source_ids=["A", "B"],
    )


@pytest.fixture
def ticket(theme, make_client, log):
    call = ("tool_use", {"name": "draft_issue", "input": PROPOSAL})
    return draft_ticket(theme, make_client(lambda body: call), log)


def test_tool_call_becomes_a_pending_draft_with_computed_facts(ticket):
    assert ticket.status is TicketStatus.PENDING
    assert ticket.title == PROPOSAL["title"]
    # From the brief, not from the model.
    assert ticket.affected_volume == 7
    assert (ticket.severity, ticket.priority) == (Severity.HIGH, "High")
    assert [c.quote for c in ticket.citations] == list(SOURCES.values())


def test_request_offers_one_strict_tool_without_forcing_it(theme, make_client, log):
    seen = []

    def reply(body):
        seen.append(body)
        return ("tool_use", {"name": "draft_issue", "input": PROPOSAL})

    draft_ticket(theme, make_client(reply), log)
    [tool] = seen[0]["tools"]
    assert tool["strict"] is True and tool["input_schema"]["additionalProperties"] is False
    assert "tool_choice" not in seen[0]  # current Sonnet models reject a forced call


@pytest.mark.parametrize(
    "answer",
    ["Here is a ticket", 503, ("tool_use", {"name": "draft_issue", "input": {"title": "Only"}})],
)
def test_unusable_draft_is_retried_then_reported(theme, make_client, log, answer):
    with pytest.raises(ModelCallFailed, match="No ticket could be drafted"):
        draft_ticket(theme, make_client(lambda body: answer), log)
    assert log.totals().calls == 2


def test_theme_without_quotes_is_refused_before_any_call(theme, make_client, log):
    with pytest.raises(ModelCallFailed, match="no verified quotes"):
        draft_ticket(theme.model_copy(update={"citations": []}), make_client(lambda b: 500), log)
    assert log.totals().calls == 0


@pytest.mark.parametrize("export", [to_markdown, to_json])
def test_export_needs_approval(ticket, export):
    edited = edit_ticket(ticket.approve(), SOURCES, title="Changed")
    for blocked in (ticket, ticket.reject(), edited):
        with pytest.raises(NotApprovedError):
            export(blocked)
    assert "Changed" in export(edited.approve())


def test_edit_reverifies_quotes(ticket):
    edited = edit_ticket(ticket, SOURCES, citations=ticket.citations[:1])
    assert [c.verified for c in edited.citations] == [True]
    with pytest.raises(ValueError, match="exactly"):
        edit_ticket(ticket, SOURCES, citations=[Citation(source_id="A", quote="billed twice")])


def test_exports_contain_every_field(ticket):
    approved = ticket.approve()
    markdown = to_markdown(approved)
    for text in (*SOURCES, *SOURCES.values(), *PROPOSAL["acceptance_criteria"], "7 reports", "High"):
        assert text in markdown
    data = json.loads(to_json(approved))
    assert data["citations"][1]["quote"] == SOURCES["B"] and SOURCES["B"] in to_json(approved)
    assert data["affected_volume"] == 7 and data["status"] == "approved"


def test_customer_text_cannot_inject_markdown(ticket):
    hostile = "![x](https://example.test/p.png)\n# Heading"
    citation = Citation(source_id="A", quote=hostile)
    approved = edit_ticket(ticket, {"A": hostile}, citations=[citation]).approve()
    assert r"> \!\[x\](https://example.test/p.png)" in to_markdown(approved)
    assert "\n> \\# Heading" in to_markdown(approved)
    assert json.loads(to_json(approved))["citations"][0]["quote"] == hostile
