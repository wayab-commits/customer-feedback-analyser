import pytest
from dotenv import dotenv_values

from src.config import ROOT, ConfigError, load_settings


@pytest.fixture
def env():
    return dict(dotenv_values(ROOT / ".env.example"))


def test_example_env_loads_with_claude_md_gates(env):
    settings = load_settings(env)
    assert settings.model_sonnet == env["MODEL_SONNET"]
    assert settings.model_haiku == env["MODEL_HAIKU"]
    gates = settings.gates
    assert (gates.min_theme_accuracy, gates.max_ungrounded_quote_rate, gates.min_recall_at_5) == (
        0.90,
        0.02,
        0.85,
    )
    assert (gates.max_cost_per_100_usd, gates.max_latency_per_100_s) == (0.05, 10)


@pytest.mark.parametrize("name", ["MODEL_SONNET", "MODEL_HAIKU", "PRICE_HAIKU_OUTPUT_PER_MTOK"])
@pytest.mark.parametrize("value", [None, "", "  "])
def test_models_and_prices_have_no_fallback(env, name, value):
    env[name] = value
    with pytest.raises(ConfigError, match=name):
        load_settings(env)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PRICE_SONNET_INPUT_PER_MTOK", "free"),
        ("PRICE_SONNET_INPUT_PER_MTOK", "-1"),
        ("PRICE_SONNET_INPUT_PER_MTOK", "nan"),
        ("DEDUP_SIMILARITY_THRESHOLD", "85"),
        ("RAG_TOP_K", "0"),
        ("MAX_CONCURRENCY", "2.5"),
        ("ENABLE_PHOENIX", "maybe"),
    ],
)
def test_invalid_values_name_the_setting(env, name, value):
    env[name] = value
    with pytest.raises(ConfigError, match=name):
        load_settings(env)


def test_estimate_cost_uses_each_models_price(env):
    env |= {
        "PRICE_SONNET_INPUT_PER_MTOK": "2",
        "PRICE_SONNET_OUTPUT_PER_MTOK": "10",
        "PRICE_HAIKU_INPUT_PER_MTOK": "0.1",
        "PRICE_HAIKU_OUTPUT_PER_MTOK": "0.5",
    }
    settings = load_settings(env)
    assert settings.estimate_cost(settings.model_sonnet, 1_000_000, 100_000) == pytest.approx(3.0)
    assert settings.estimate_cost(settings.model_haiku, 1_000_000, 100_000) == pytest.approx(0.15)
    with pytest.raises(ConfigError, match="other-model"):
        settings.estimate_cost("other-model", 1, 1)


def test_missing_or_placeholder_key_fails_only_when_needed(env):
    for value in (None, "", env["ANTHROPIC_API_KEY"]):
        settings = load_settings({**env, "ANTHROPIC_API_KEY": value})
        with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
            settings.require_api_key()


def test_api_key_is_not_in_repr(env):
    settings = load_settings({**env, "ANTHROPIC_API_KEY": "test-key-value"})
    assert settings.require_api_key() == "test-key-value"
    assert "test-key-value" not in repr(settings)
