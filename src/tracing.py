"""Optional tracing of Claude calls to a local Arize Phoenix server (ENABLE_PHOENIX=true).

Phoenix runs in its own environment, because it needs an older anthropic SDK than this app.
The app only sends OpenTelemetry spans to it, using Phoenix's OpenInference attribute names.
Spans contain the prompts and answers, feedback text included, and go to this machine only.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

import anthropic

from src.config import ConfigError, Settings

ENDPOINT = "http://localhost:6006/v1/traces"
PROJECT = "customer-feedback-analyser"


@lru_cache(maxsize=1)
def _provider() -> Any:
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        raise ConfigError(
            "ENABLE_PHOENIX is true, but the tracing packages are missing. "
            "Run: pip install -r requirements-tracing.txt"
        ) from None
    provider = TracerProvider(resource=Resource({"openinference.project.name": PROJECT}))
    # Sends in the background, so an unreachable Phoenix never breaks or slows a run.
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=ENDPOINT)))
    return provider


def check_tracing(settings: Settings) -> None:
    """Fail early, with a clear message, if tracing is on but not installed."""
    if settings.enable_phoenix:
        _provider()


@contextmanager
def trace_call(
    settings: Settings, run_id: str, step: str, model: str, request: dict[str, Any]
) -> Iterator[Callable[[anthropic.types.Message], None]]:
    """Trace one model call. The block passes the response to the yielded function."""
    if not settings.enable_phoenix:
        yield lambda message: None
        return

    with _provider().get_tracer(__name__).start_as_current_span(step) as span:
        span.set_attributes(
            {
                "openinference.span.kind": "LLM",
                "session.id": run_id,
                "llm.model_name": model,
                "llm.input_messages.0.message.role": "system",
                "llm.input_messages.0.message.content": request.get("system", ""),
                "input.value": request["messages"][-1]["content"],
            }
        )

        def record(message: anthropic.types.Message) -> None:
            output = "".join(
                block.text if block.type == "text" else json.dumps(block.input, ensure_ascii=False)
                for block in message.content
                if block.type in {"text", "tool_use"}
            )
            span.set_attributes(
                {
                    "output.value": output,
                    "llm.token_count.prompt": message.usage.input_tokens,
                    "llm.token_count.completion": message.usage.output_tokens,
                    "llm.token_count.total": message.usage.input_tokens
                    + message.usage.output_tokens,
                }
            )

        yield record
