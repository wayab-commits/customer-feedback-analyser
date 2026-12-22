import json
from dataclasses import replace

import anthropic
import pytest

from src.config import ROOT
from src.extraction import (
    SEVERITY_PROMPT,
    SYSTEM_PROMPT,
    ExtractionResult,
    extract_feedback,
    unify_clusters,
)
from src.schemas import ExtractedFeedback, Language, Theme


def sent_ids(body):
    return [entry["source_id"] for entry in json.loads(body["messages"][0]["content"])]


def run(items, client, log):
    return extract_feedback(items, {item.source_id: 7 for item in items}, client, log)


def test_batches_cover_every_item_in_order(feedback, extracted, make_client, log):
    bodies = []

    def reply(body):
        bodies.append(body)
        return {"items": [extracted(i) for i in reversed(sent_ids(body))]}

    items = [feedback(f"F{n}") for n in range(23)]
    result = run(items, make_client(reply), log)
    assert [i.source_id for i in result.items] == [i.source_id for i in items]
    assert result.failures == []
    assert sorted(len(sent_ids(b)) for b in bodies) == [3, 5, 5, 5, 5]
    assert {b["model"] for b in bodies} == {log.settings.model_haiku}
    assert bodies[0]["output_config"]["format"]["type"] == "json_schema"
    assert bodies[0]["thinking"] == {"type": "disabled"}
    assert result.items[0].cluster_id == 7


def test_arabic_text_is_sent_readable_and_language_comes_from_code(
    feedback, extracted, make_client, log
):
    text = "التطبيق بطيء جداً"

    def reply(body):
        assert text in body["messages"][0]["content"]
        return {"items": [extracted("A", quotes=[text])]}

    item = run([feedback("A", text)], make_client(reply), log).items[0]
    assert item.language is Language.AR and item.quotes == [text]


def test_only_failed_items_are_retried(feedback, extracted, make_client, log):
    requests = []

    def reply(body):
        requests.append(sent_ids(body))
        bad = {"severity": "Urgent"} if len(requests) == 1 else {}
        return {"items": [extracted(i, **(bad if i == "B" else {})) for i in requests[-1]]}

    result = run([feedback("A"), feedback("B")], make_client(reply), log)
    assert requests == [["A", "B"], ["B"]]
    assert [i.source_id for i in result.items] == ["A", "B"] and result.failures == []


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("not json", "malformed JSON"),
        ({"items": []}, "missing from response"),
        (("max_tokens", '{"items": ['), "max_tokens"),
        (("refusal", ""), "refusal"),
        (529, "API error"),
        (429, "API error"),
    ],
)
def test_items_that_fail_twice_are_reported(feedback, make_client, log, answer, reason):
    calls = []

    def reply(body):
        calls.append(body)
        return answer

    result = run([feedback("A"), feedback("B")], make_client(reply), log)
    assert result.items == [] and len(calls) == 2
    assert [f.source_id for f in result.failures] == ["A", "B"]
    assert all(reason in f.reason for f in result.failures)


def test_bad_api_key_stops_the_run(feedback, make_client, log):
    with pytest.raises(anthropic.AuthenticationError):
        run([feedback("A")], make_client(lambda body: 401), log)


def test_model_can_be_overridden_for_benchmarks(feedback, extracted, make_client, log):
    models = []

    def reply(body):
        models.append(body["model"])
        return {"items": [extracted("A")]}

    sonnet = log.settings.model_sonnet
    extract_feedback([feedback("A")], {"A": 0}, make_client(reply), log, model=sonnet)
    assert models == [sonnet]


def test_batch_size_comes_from_settings(feedback, extracted, make_client, log):
    log.settings = replace(log.settings, extraction_batch_size=1)
    client = make_client(lambda body: {"items": [extracted(i) for i in sent_ids(body)]})
    run([feedback("A"), feedback("B")], client, log)
    assert log.totals().calls == 2


def unified(*items):
    """Run unify_clusters on (cluster_id, theme, severity, extra fields) tuples."""
    extraction = ExtractionResult(
        items=[
            ExtractedFeedback(
                source_id=f"F{n}",
                theme=theme,
                severity=severity,
                cluster_id=cluster,
                language=Language.EN,
                **{
                    "secondary_themes": [],
                    "feature_area": "",
                    "quotes": [],
                    "sentiment": "negative",
                    "is_noise": False,
                    **extra,
                },
            )
            for n, (cluster, theme, severity, extra) in enumerate(items)
        ],
        failures=[],
    )
    return unify_clusters(extraction).items


def test_cluster_takes_the_majority_and_keeps_the_losing_theme():
    items = unified(
        (1, Theme.PAYMENTS, "High", {}),
        (1, Theme.FEES_REFUNDS, "Medium", {}),
        (1, Theme.PAYMENTS, "High", {}),
        (2, Theme.LOGIN, "Low", {}),
    )
    assert [i.theme for i in items] == [Theme.PAYMENTS] * 3 + [Theme.LOGIN]
    assert [i.severity.value for i in items] == ["High", "High", "High", "Low"]
    assert items[1].secondary_themes == [Theme.FEES_REFUNDS]


def test_cluster_ties_go_to_the_more_severe_item():
    items = unified((1, Theme.FEES_REFUNDS, "Medium", {}), (1, Theme.PAYMENTS, "High", {}))
    assert {i.theme for i in items} == {Theme.PAYMENTS}
    assert {i.severity.value for i in items} == {"High"}


def test_noise_does_not_vote():
    items = unified((1, Theme.NOISE, "Low", {"is_noise": True}), (1, Theme.LOGIN, "High", {}))
    assert [i.theme for i in items] == [Theme.NOISE, Theme.LOGIN]


def test_severity_examples_only_extend_the_baseline_prompt():
    before, after = SYSTEM_PROMPT.splitlines(), SEVERITY_PROMPT.splitlines()
    assert [line for line in after if line in before] == before
    golden = json.loads((ROOT / "evals" / "golden_dataset.json").read_text(encoding="utf-8"))
    for line in set(after) - set(before):
        assert not any(case["raw_text"] in line for case in golden["cases"])
