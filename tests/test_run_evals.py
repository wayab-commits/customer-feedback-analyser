"""The eval runner end to end on a fake network: perfect answers must score 100%."""
import csv
import json
from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from evals import run_evals
from evals.run_evals import CONFIGS, GOLDEN, load_golden, load_queries, score_config
from src.telemetry import RunLog

RUNS = 2


@pytest.fixture
def benchmark(monkeypatch, settings, tmp_path, make_client, extracted):
    golden = {case["id"]: case for case in load_golden()}

    def reply(body):
        payload = json.loads(body["messages"][0]["content"])
        if isinstance(payload, list) and "source_id" in payload[0]:
            items = []
            for entry in payload:
                case = golden.get(entry["source_id"])
                if case is None:
                    items.append(extracted(entry["source_id"], quotes=[entry["raw_text"]]))
                    continue
                theme, *others = run_evals.split_themes(case["expected_theme"])
                items.append(
                    extracted(
                        case["id"],
                        theme=theme,
                        secondary_themes=others,
                        severity=case["expected_severity"],
                        quotes=case["expected_quotes"],
                        is_noise=theme.startswith("Spam"),
                    )
                )
            return {"items": items}
        if isinstance(payload, list):
            return {"themes": [{"theme": t["theme"], "summary": "It is slow."} for t in payload]}
        if "sources" in payload:
            claims = [{"claim": "One", "supported": True}, {"claim": "Two", "supported": False}]
            return {"claims": claims}
        if "pick" in payload:
            query = next(q for q in load_queries() if q["question"] == payload["question"])
            return {"source_ids": query["relevant_ids"]}
        first = payload["feedback"][0]
        citation = {"source_id": first["source_id"], "quote": first["raw_text"]}
        return {"answer": "Yes.", "citations": [citation], "insufficient_evidence": False}

    # Nothing is similar to anything, so no clusters form.
    fake_embed = lambda texts, name: np.eye(len(texts), 128)  # noqa: E731
    monkeypatch.setattr("src.clustering.embed", fake_embed)
    monkeypatch.setattr("src.rag.embed", fake_embed)
    monkeypatch.setattr(run_evals, "embed", fake_embed)
    monkeypatch.setattr(run_evals, "network_delay", lambda: 0.02)
    monkeypatch.setattr(run_evals, "load_model", lambda name: None)
    monkeypatch.setattr(run_evals, "RunLog", partial(RunLog, directory=tmp_path))
    return lambda max_cost=100: run_evals.run_benchmark(
        settings, make_client(reply), RUNS, max_cost
    )


def score(config, data, settings):
    metrics, failures = score_config(config, data, load_golden(), load_queries(), settings)
    return {m.metric: m for m in metrics}, failures


def test_perfect_answers_score_100_percent(benchmark, settings, tmp_path):
    before = GOLDEN.read_bytes()
    data = json.loads(json.dumps(benchmark()))  # as saved for --rescore
    assert len(data["pipeline_runs"]) == RUNS * len(CONFIGS)
    assert all(len(r["raw_items"]) == 100 for r in data["pipeline_runs"])

    everything = []
    for config in CONFIGS:
        metrics, failures = score(config, data, settings)
        everything += metrics.values()
        assert metrics["Theme accuracy"].value == 1
        assert metrics["Theme accuracy"].passed
        assert metrics["Severity accuracy"].value == 1
        assert metrics["Secondary themes: precision"].value == 1
        assert metrics["Secondary themes: recall"].value == 1
        assert metrics["Quotes found verbatim (model output)"].value == 1
        assert metrics["Duplicate pairs merged"].value == 0
        assert metrics["RAG faithfulness (claims supported)"].value == 0.5
        assert len(data["retrieved"][config.rag]) == (RUNS if config.rerank else 1)
        kinds = {f.kind for f in failures}
        assert not kinds & {"theme", "severity", "ungrounded_quote"}
        assert "duplicate_missed" in kinds
    run_evals.write_results(data, everything, failures, tmp_path / "out")
    rows = list(csv.DictReader((tmp_path / "out" / "results.csv").open(encoding="utf-8")))
    assert len(rows) == len(everything)
    assert "Theme accuracy" in (tmp_path / "out" / "results.md").read_text(encoding="utf-8")
    assert GOLDEN.read_bytes() == before


def test_wrong_answers_are_counted_and_listed(benchmark, settings):
    data = benchmark()
    plain, checked = CONFIGS[0], CONFIGS[1]
    for run in data["pipeline_runs"]:
        if run["run"] == 1:
            run["items"]["FB-019"]["severity"] = "Low"  # Arabic
            del run["items"]["FB-001"]  # the model returned nothing
            run["raw_items"]["FB-002"]["quotes"] = ["not in the text"]

    metrics, failures = score(plain, data, settings)
    assert metrics["Theme accuracy"].value == pytest.approx(1 - 1 / 80)
    arabic = sum(case["language"] == "ar" for case in load_golden())
    name = f"Severity accuracy: ar ({arabic} cases)"
    assert metrics[name].value == pytest.approx(1 - 1 / (arabic * RUNS))
    assert ("severity", "FB-019", "Low (1)", "1/2") in {
        (f.kind, f.case_id, f.got, f.count) for f in failures
    }
    assert ("theme", "FB-001", "no result (1)") in {(f.kind, f.case_id, f.got) for f in failures}
    # Without the verifier the bad quote reaches the user. With it, only the raw rate drops.
    assert metrics["Ungrounded quotes shown to user"].value > 0
    metrics, _ = score(checked, data, settings)
    assert metrics["Ungrounded quotes shown to user"].value == 0
    assert metrics["Quotes found verbatim (model output)"].value < 1


def test_run_stops_at_the_cost_limit(benchmark):
    with pytest.raises(SystemExit, match="over the"):
        benchmark(max_cost=0.0001)


def test_estimate_grows_with_runs(settings):
    assert 0 < run_evals.estimate(settings, 1, 23) < run_evals.estimate(settings, 5, 23)
    free = replace(settings.price_sonnet, input_per_mtok=0, output_per_mtok=0)
    assert run_evals.estimate(replace(settings, price_sonnet=free), 5, 23) < 0.2


def test_rag_queries_point_to_real_items():
    known = {item.source_id for item in run_evals.build_corpus(load_golden())}
    queries = load_queries()
    assert len({q["id"] for q in queries}) == len(queries)
    for query in queries:
        assert set(query["relevant_ids"]) <= known
        assert len(query["relevant_ids"]) <= 5  # or recall@5 could not reach 100%
