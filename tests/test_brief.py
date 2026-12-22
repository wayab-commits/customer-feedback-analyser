import json

import pytest

from src.brief import NO_QUOTES_SUMMARY, NO_SUMMARY, build_brief, format_slack
from src.extraction import ExtractionResult
from src.pipeline import run_pipeline
from src.schemas import ExtractedFeedback, ParseFailure, Severity, Theme

TEXT = "The app is slow and I was charged twice"


@pytest.fixture
def brief_for(feedback, extracted, make_client, log):
    """Build a brief from (id, cluster, changes) rows."""

    def build(rows, reply=None, failures=()):
        def summarize(body):
            themes = json.loads(body["messages"][0]["content"])
            return {"themes": [{"theme": t["theme"], "summary": "It is a problem."} for t in themes]}

        items = [feedback(i, TEXT) for i, _, _ in rows]
        items += [feedback(f.source_id, TEXT) for f in failures]
        results = [
            ExtractedFeedback(**extracted(i, **changes), language="en", cluster_id=cluster)
            for i, cluster, changes in rows
        ]
        client = make_client(reply or summarize)
        return build_brief(items, ExtractionResult(results, list(failures)), client, log, "Test")

    return build


PAYMENT = {"theme": "Payments & checkout failures", "quotes": ["charged twice"]}


def test_ranks_by_frequency_times_severity(brief_for):
    brief = brief_for(
        [
            ("A", 0, {}),
            ("B", 0, {}),
            ("C", 1, {}),
            ("D", 2, {**PAYMENT, "severity": "Critical"}),
            ("E", 3, {**PAYMENT, "severity": "High"}),
        ]
    )
    payments, speed = brief.themes
    assert (payments.rank, payments.theme, payments.priority_score) == (1, Theme.PAYMENTS, 7)
    assert (speed.rank, speed.theme, speed.priority_score) == (2, Theme.PERFORMANCE, 6)
    # Duplicates count toward volume but not toward unique issues.
    assert (speed.frequency, speed.unique_issues) == (3, 2)
    assert speed.severity_counts[Severity.MEDIUM] == 3
    assert speed.source_ids == ["A", "B", "C"]
    # Quotes from the most severe item come first.
    assert [c.source_id for c in payments.citations] == ["D", "E"]


def test_every_item_is_accounted_for(brief_for):
    brief = brief_for(
        [
            ("A", 0, {}),
            ("B", 1, {"is_noise": True}),
            ("C", 2, {"theme": "Spam / non-product noise"}),
            ("D", 3, {"sentiment": "positive"}),
        ],
        failures=[ParseFailure(source_id="E", reason="malformed JSON")],
    )
    assert (brief.total_items, brief.noise_items, brief.praise_items) == (5, 2, 1)
    assert brief.failed_ids == ["E"]
    assert [t.source_ids for t in brief.themes] == [["A"]]


def test_invented_quote_is_dropped_and_never_reaches_the_summary(brief_for):
    sent = []

    def reply(body):
        sent.append(body["messages"][0]["content"])
        return {"themes": [{"theme": "Performance & speed", "summary": "Slow."}]}

    brief = brief_for(
        [("A", 0, {"quotes": ["app is slow", "worst app ever"]}), ("B", 1, {**PAYMENT, "quotes": ["paid double"]})],
        reply,
    )
    assert [c.quote for c in brief.dropped_quotes] == ["worst app ever", "paid double"]
    assert all(c.verified for t in brief.themes for c in t.citations)
    assert len(sent) == 1 and "worst app" not in sent[0] and "paid double" not in sent[0]
    summaries = {t.theme: t.summary for t in brief.themes}
    assert summaries == {Theme.PERFORMANCE: "Slow.", Theme.PAYMENTS: NO_QUOTES_SUMMARY}


@pytest.mark.parametrize(
    "answer",
    [
        "not json",
        503,
        ("refusal", ""),
        {"themes": []},
        {"themes": [{"theme": "Performance & speed", "summary": 'Users say "it is awful".'}]},
    ],
)
def test_unusable_summary_is_retried_then_marked(brief_for, log, answer):
    brief = brief_for([("A", 0, {})], lambda body: answer)
    assert brief.themes[0].summary == NO_SUMMARY
    assert brief.themes[0].citations
    assert log.totals().calls == 2


def test_nothing_to_report_makes_no_model_call(brief_for, log):
    assert brief_for([("A", 0, {"is_noise": True})]).themes == []
    assert log.totals().calls == 0


def test_pipeline_runs_end_to_end(feedback, extracted, make_client, log):
    import numpy as np

    def reply(body):
        payload = json.loads(body["messages"][0]["content"])
        if body["model"] == log.settings.model_haiku:
            return {"items": [extracted(entry["source_id"]) for entry in payload]}
        return {"themes": [{"theme": t["theme"], "summary": "Slow."} for t in payload]}

    items = [feedback(f"F{n}", TEXT) for n in range(12)]
    result = run_pipeline(
        items, "Test", make_client(reply), log, embedder=lambda texts: np.ones((len(texts), 1))
    )
    theme = result.brief.themes[0]
    assert (theme.frequency, theme.unique_issues, theme.summary) == (12, 1, "Slow.")
    assert result.brief.run_id == log.run_id
    assert result.totals.calls == 4  # three extraction batches of up to 5 and one synthesis


def test_slack_post_shows_top_themes_with_verbatim_quotes(brief_for):
    names = [t.value for t in Theme if t is not Theme.NOISE][:7]
    brief = brief_for([(f"F{n}", n, {"theme": name}) for n, name in enumerate(names)])
    post = format_slack(brief, "Synthetic")
    assert post.startswith("*Morning Roadmap Brief: Test*")
    assert post.count("\n> app is slow (`F") == 5
    assert "1 report, top severity Medium" in post
    assert "_2 more themes in the full brief_" in post and post.endswith("_Synthetic_")
    assert "&amp;" not in post


def test_slack_post_keeps_every_line_of_a_quote_quoted(brief_for):
    text = "slow\nand broken"
    brief = brief_for([("A", 0, {})])
    citation = brief.themes[0].citations[0].model_copy(update={"quote": text})
    theme = brief.themes[0].model_copy(update={"citations": [citation]})
    assert "> slow\n> and broken (`A`)" in format_slack(brief.model_copy(update={"themes": [theme]}))


def test_summaries_are_written_in_parallel_calls_of_four(brief_for):
    sizes = []

    def reply(body):
        themes = json.loads(body["messages"][0]["content"])
        sizes.append(len(themes))
        return {"themes": [{"theme": t["theme"], "summary": f"On {t['theme']}"} for t in themes]}

    names = [theme.value for theme in list(Theme)[:10]]
    brief = brief_for([(n, i, {"theme": n}) for i, n in enumerate(names)], reply)
    assert sorted(sizes) == [2, 4, 4]
    assert all(t.summary == f"On {t.theme.value}" for t in brief.themes)
