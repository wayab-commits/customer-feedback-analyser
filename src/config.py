"""Settings read from the environment (.env locally, secrets when deployed).

Model IDs and prices have no fallback in code: a missing value is an error, so a
run can never use or cost a model that was not configured.
"""
from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
API_KEY_PLACEHOLDER = "your-anthropic-api-key-here"


class ConfigError(ValueError):
    """A setting is missing or invalid."""


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens."""

    input_per_mtok: float
    output_per_mtok: float


@dataclass(frozen=True)
class ShipGates:
    """Hard ship gates from CLAUDE.md section 8. Rates are fractions (0.90 = 90%)."""

    min_theme_accuracy: float
    max_ungrounded_quote_rate: float
    min_recall_at_5: float
    max_cost_per_100_usd: float
    max_latency_per_100_s: float


@dataclass(frozen=True)
class Settings:
    model_sonnet: str
    model_haiku: str
    price_sonnet: ModelPrice
    price_haiku: ModelPrice
    embedding_model: str
    dedup_similarity_threshold: float
    rag_top_k: int
    rag_candidates: int
    extraction_batch_size: int
    max_concurrency: int
    summary_themes_per_call: int
    session_budget_usd: float
    enable_phoenix: bool
    gates: ShipGates
    # repr=False keeps the key out of logs and tracebacks that print settings.
    api_key: str | None = field(default=None, repr=False)

    def require_api_key(self) -> str:
        """Return the key, or fail. Call this only right before a model call."""
        if not self.api_key:
            raise ConfigError("ANTHROPIC_API_KEY is not set. Add it to .env.")
        return self.api_key

    def estimate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Estimated USD for one call, at the flat per-token prices in the environment."""
        prices = {self.model_sonnet: self.price_sonnet, self.model_haiku: self.price_haiku}
        if model not in prices:
            raise ConfigError(f"No price configured for model {model!r}")
        price = prices[model]
        return (
            input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok
        ) / 1_000_000


def _text(env: Mapping[str, str | None], name: str, default: str | None = None) -> str:
    value = (env.get(name) or "").strip()
    if value:
        return value
    if default is None:
        raise ConfigError(f"{name} is not set. Copy it from .env.example into .env.")
    return default


def _number(
    env: Mapping[str, str | None],
    name: str,
    default: str | None = None,
    maximum: float = math.inf,
) -> float:
    raw = _text(env, name, default)
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None
    if not math.isfinite(value) or not 0 <= value <= maximum:
        raise ConfigError(f"{name} is out of range: {raw!r}")
    return value


def _positive_int(env: Mapping[str, str | None], name: str, default: str) -> int:
    raw = _text(env, name, default)
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}") from None
    if value < 1:
        raise ConfigError(f"{name} must be at least 1, got {raw!r}")
    return value


def _flag(env: Mapping[str, str | None], name: str, default: str) -> bool:
    raw = _text(env, name, default).lower()
    if raw not in {"true", "false"}:
        raise ConfigError(f"{name} must be true or false, got {raw!r}")
    return raw == "true"


def load_settings(env: Mapping[str, str | None] | None = None) -> Settings:
    """Build settings from `env`, or from .env overridden by real environment variables."""
    if env is None:
        env = {**dotenv_values(ROOT / ".env"), **{k: v for k, v in os.environ.items() if v}}

    api_key = (env.get("ANTHROPIC_API_KEY") or "").strip()
    return Settings(
        model_sonnet=_text(env, "MODEL_SONNET"),
        model_haiku=_text(env, "MODEL_HAIKU"),
        price_sonnet=ModelPrice(
            _number(env, "PRICE_SONNET_INPUT_PER_MTOK"),
            _number(env, "PRICE_SONNET_OUTPUT_PER_MTOK"),
        ),
        price_haiku=ModelPrice(
            _number(env, "PRICE_HAIKU_INPUT_PER_MTOK"),
            _number(env, "PRICE_HAIKU_OUTPUT_PER_MTOK"),
        ),
        embedding_model=_text(
            env, "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        ),
        dedup_similarity_threshold=_number(env, "DEDUP_SIMILARITY_THRESHOLD", "0.60", maximum=1),
        rag_top_k=_positive_int(env, "RAG_TOP_K", "5"),
        rag_candidates=_positive_int(env, "RAG_CANDIDATES", "20"),
        extraction_batch_size=_positive_int(env, "EXTRACTION_BATCH_SIZE", "5"),
        max_concurrency=_positive_int(env, "MAX_CONCURRENCY", "20"),
        summary_themes_per_call=_positive_int(env, "SUMMARY_THEMES_PER_CALL", "4"),
        session_budget_usd=_number(env, "SESSION_BUDGET_USD", "0.50"),
        enable_phoenix=_flag(env, "ENABLE_PHOENIX", "false"),
        gates=ShipGates(
            min_theme_accuracy=_number(env, "GATE_MIN_THEME_ACCURACY", "0.90", maximum=1),
            max_ungrounded_quote_rate=_number(
                env, "GATE_MAX_UNGROUNDED_QUOTE_RATE", "0.02", maximum=1
            ),
            min_recall_at_5=_number(env, "GATE_MIN_RECALL_AT_5", "0.85", maximum=1),
            max_cost_per_100_usd=_number(env, "GATE_MAX_COST_PER_100_USD", "0.05"),
            max_latency_per_100_s=_number(env, "GATE_MAX_LATENCY_PER_100_S", "10"),
        ),
        api_key=None if api_key in {"", API_KEY_PLACEHOLDER} else api_key,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The process-wide settings, loaded once."""
    return load_settings()
