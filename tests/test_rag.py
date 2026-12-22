import json

import numpy as np
import pytest

from src.llm import ModelCallFailed
from src.rag import answer_question, retrieve
from src.schemas import Language

AR = "الدفع اتخصم مرتين وما رجعت الفلوس"


@pytest.fixture
def items(feedback):
    return [feedback("A", "I was charged twice"), feedback("B", AR), feedback("C", "Nice app")]


def reply_with(citations, answer="Some payments went through twice.", insufficient=False):
    return {"answer": answer, "citations": citations, "insufficient_evidence": insufficient}


def test_retrieve_returns_the_closest_items_first(items, settings):
    vectors = np.array([[0.6, 0.8], [1.0, 0.0], [0.0, 1.0]])
    found = retrieve("q", items, vectors, settings, embedder=lambda texts: np.array([[1.0, 0.0]]))
    assert [i.source_id for i in found] == ["B", "A", "C"]


def test_retrieve_respects_top_k(feedback, settings):
    items = [feedback(f"F{n}") for n in range(9)]
    found = retrieve("q", items, np.ones((9, 1)), settings, embedder=lambda texts: np.ones((1, 1)))
    assert len(found) == settings.rag_top_k == 5


def test_answer_keeps_only_verified_citations(items, make_client, log):
    quotes = [
        {"source_id": "A", "quote": "charged twice"},
        {"source_id": "B", "quote": "الدفع اتخصم مرتين"},
        {"source_id": "B", "quote": "Payment was deducted twice"},  # translation
        {"source_id": "Z", "quote": "charged twice"},  # not retrieved
    ]
    result = answer_question("ما مشاكل الدفع؟", items, make_client(lambda b: reply_with(quotes)), log)
    assert result.language is Language.AR
    assert [c.source_id for c in result.citations] == ["A", "B"]
    assert all(c.verified for c in result.citations)
    assert len(result.dropped_quotes) == 2
    assert result.retrieved_ids == ["A", "B", "C"]


def test_only_retrieved_items_are_sent(items, make_client, log):
    seen = []

    def reply(body):
        seen.append(json.loads(body["messages"][0]["content"]))
        return reply_with([{"source_id": "A", "quote": "charged twice"}])

    answer_question("Payments?", items[:1], make_client(reply), log)
    assert [f["source_id"] for f in seen[0]["feedback"]] == ["A"]


def test_insufficient_evidence_needs_no_citation(items, make_client, log):
    client = make_client(lambda b: reply_with([], "The feedback does not cover this.", True))
    result = answer_question("What about refunds in Oman?", items, client, log)
    assert result.insufficient_evidence and result.citations == []
    assert log.totals().calls == 1


@pytest.mark.parametrize(
    "answer",
    [
        reply_with([]),
        reply_with([{"source_id": "A", "quote": "billed two times"}]),
        "not json",
        503,
        ("refusal", ""),
    ],
)
def test_ungrounded_answer_is_retried_then_withheld(items, make_client, log, answer):
    with pytest.raises(ModelCallFailed, match="No grounded answer"):
        answer_question("Payments?", items, make_client(lambda b: answer), log)
    assert log.totals().calls == 2
