from dataclasses import replace

import pytest

pytest.importorskip("opentelemetry.sdk")
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.telemetry import RunLog

REQUEST = {"model": "claude-haiku-5-5", "max_tokens": 10, "system": "Rules",
           "messages": [{"role": "user", "content": "مرحبا"}]}


@pytest.fixture
def exporter(monkeypatch):
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr("src.tracing._provider", lambda: provider)
    return memory


def test_enabled_records_prompt_answer_and_tokens(exporter, settings, make_client, tmp_path):
    log = RunLog(replace(settings, enable_phoenix=True, api_key="secret-key"), tmp_path)
    log.call(make_client(lambda body: "done"), "extraction", **REQUEST)
    (span,) = exporter.get_finished_spans()
    assert span.name == "extraction"
    assert span.attributes["input.value"] == "مرحبا"
    assert span.attributes["output.value"] == "done"
    assert span.attributes["llm.token_count.total"] == 1200
    assert "secret-key" not in span.to_json()


def test_disabled_sends_nothing(exporter, settings, make_client, tmp_path):
    log = RunLog(settings, tmp_path)
    log.call(make_client(lambda body: "done"), "extraction", **REQUEST)
    assert exporter.get_finished_spans() == ()
