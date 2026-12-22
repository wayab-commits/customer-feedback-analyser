"""Shared request handling for every Claude call. Prompts stay in the step modules."""
from __future__ import annotations

import json
from typing import Any

import anthropic
from pydantic import BaseModel

from src.telemetry import RunLog

MAX_TOKENS = 16_000

# Worth another attempt. Anything else, such as a bad key or model ID, stops the run.
TRANSIENT_ERRORS = (
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
)


class ModelCallFailed(RuntimeError):
    """The model gave no usable output. The message is safe to show to users."""


def send(
    client: anthropic.Anthropic,
    log: RunLog,
    step: str,
    *,
    model: str,
    system: str,
    payload: Any,
    expected_stop: str = "end_turn",
    **options: Any,
) -> anthropic.types.Message:
    """Send `payload` as JSON data in one logged request and check how it ended."""
    try:
        message = log.call(
            client,
            step,
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            **options,
        )
    except TRANSIENT_ERRORS as exc:
        raise ModelCallFailed(f"API error: {type(exc).__name__}") from exc
    if message.stop_reason != expected_stop:
        raise ModelCallFailed(f"model stopped early: {message.stop_reason}")
    return message


def request_json(
    client: anthropic.Anthropic,
    log: RunLog,
    step: str,
    *,
    model: str,
    system: str,
    payload: Any,
    schema: type[BaseModel],
    thinking: bool = True,
) -> str:
    """Return the raw JSON text of a schema-constrained answer. The caller validates it.

    `thinking=False` works on Haiku only: current Sonnet models reject it.
    """
    options: dict[str, Any] = {} if thinking else {"thinking": {"type": "disabled"}}
    message = send(
        client,
        log,
        step,
        model=model,
        system=system,
        payload=payload,
        output_config={
            "effort": "low",
            "format": {"type": "json_schema", "schema": anthropic.transform_schema(schema)},
        },
        **options,
    )
    # Responses can start with thinking blocks, so select by type, not position.
    return "".join(block.text for block in message.content if block.type == "text")
