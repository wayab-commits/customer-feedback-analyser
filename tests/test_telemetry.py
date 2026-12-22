import json
from concurrent.futures import ThreadPoolExecutor

import anthropic
import pytest

from src.config import ConfigError

REQUEST = {"max_tokens": 100, "messages": [{"role": "user", "content": "private feedback"}]}


def records(log):
    return [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]


def test_call_logs_tokens_latency_and_cost_but_no_content(make_client, log):
    model = log.settings.model_haiku
    log.call(make_client(lambda body: "secret answer"), "extraction", model=model, **REQUEST)
    [record] = records(log)
    assert (record["input_tokens"], record["output_tokens"]) == (1000, 200)
    assert record["cost_usd"] == pytest.approx(log.settings.estimate_cost(model, 1000, 200))
    assert record["cost_usd"] > 0 and record["latency_seconds"] >= 0
    assert (record["step"], record["model"], record["run_id"]) == ("extraction", model, log.run_id)
    raw = log.path.read_text(encoding="utf-8")
    assert not any(text in raw for text in ("private feedback", "secret answer", "test-key"))


def test_failed_call_is_logged_and_raised(make_client, log):
    with pytest.raises(anthropic.RateLimitError):
        log.call(make_client(lambda body: 429), "synthesis", model=log.settings.model_sonnet, **REQUEST)
    assert records(log)[0]["error"] == "RateLimitError"
    assert log.totals().failed_calls == 1


def test_model_without_a_price_is_refused_before_sending(make_client, log):
    sent = []
    with pytest.raises(ConfigError):
        log.call(make_client(sent.append), "extraction", model="unpriced", **REQUEST)
    assert sent == []


def test_parallel_calls_and_summary(make_client, log):
    client = make_client(lambda body: "ok")
    model = log.settings.model_haiku
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: log.call(client, "extraction", model=model, **REQUEST), range(20)))
    totals = log.finish(items=100)
    lines = records(log)
    assert len(lines) == 21 and totals.calls == 20
    assert totals.input_tokens == 20_000 and totals.output_tokens == 4_000
    assert lines[-1]["event"] == "run_summary" and lines[-1]["items"] == 100
    assert lines[-1]["cost_usd"] == pytest.approx(sum(r["cost_usd"] for r in lines[:-1]))
