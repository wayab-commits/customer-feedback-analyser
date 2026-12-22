"""Log tokens, latency and estimated cost per model call to runs/ as JSONL.

Records never contain prompts, feedback text or API keys.
"""
from __future__ import annotations

import datetime as dt
import json
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic

from src.config import ROOT, Settings
from src.tracing import trace_call


@dataclass(frozen=True)
class RunTotals:
    calls: int
    failed_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    wall_seconds: float


class RunLog:
    """One pipeline run. Every model call goes through `call`, so none goes unlogged."""

    def __init__(self, settings: Settings, directory: Path = ROOT / "runs") -> None:
        self.settings = settings
        self.run_id = f"{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
        self.path = directory / f"{self.run_id}.jsonl"
        self._started = time.perf_counter()
        self._calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()  # extraction batches log from several threads

    def _write(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    def call(
        self, client: anthropic.Anthropic, step: str, *, model: str, **request: Any
    ) -> anthropic.types.Message:
        """Send one Messages request and log it, including when it fails."""
        self.settings.estimate_cost(model, 0, 0)  # fail before spending if no price is set
        record: dict[str, Any] = {
            "event": "model_call",
            "run_id": self.run_id,
            "timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "step": step,
            "model": model,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "stop_reason": None,
            "error": None,
        }
        started = time.perf_counter()
        try:
            with trace_call(self.settings, self.run_id, step, model, request) as trace:
                message = client.messages.create(model=model, **request)
                trace(message)
            usage = message.usage
            record["input_tokens"] = usage.input_tokens
            record["output_tokens"] = usage.output_tokens
            record["cost_usd"] = self.settings.estimate_cost(
                model, usage.input_tokens, usage.output_tokens
            )
            record["stop_reason"] = message.stop_reason
            return message
        except Exception as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            record["latency_seconds"] = round(time.perf_counter() - started, 3)
            with self._lock:
                self._calls.append(record)
                self._write(record)

    def totals(self) -> RunTotals:
        with self._lock:
            calls = list(self._calls)
        return RunTotals(
            calls=len(calls),
            failed_calls=sum(c["error"] is not None for c in calls),
            input_tokens=sum(c["input_tokens"] for c in calls),
            output_tokens=sum(c["output_tokens"] for c in calls),
            cost_usd=sum(c["cost_usd"] for c in calls),
            wall_seconds=time.perf_counter() - self._started,
        )

    def finish(self, items: int) -> RunTotals:
        """Write the run summary. Wall time is end to end, not the sum of the calls."""
        totals = self.totals()
        with self._lock:
            self._write(
                {
                    "event": "run_summary",
                    "run_id": self.run_id,
                    "items": items,
                    **vars(totals),
                    "wall_seconds": round(totals.wall_seconds, 3),
                }
            )
        return totals
