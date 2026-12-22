import json

import httpx2
import pytest
from anthropic import Anthropic, DefaultHttpxClient
from dotenv import dotenv_values

from src.config import ROOT, load_settings
from src.ingest import detect_language
from src.schemas import FeedbackItem
from src.telemetry import RunLog


@pytest.fixture
def settings():
    return load_settings(dotenv_values(ROOT / ".env.example"))


@pytest.fixture
def log(settings, tmp_path):
    return RunLog(settings, tmp_path)


@pytest.fixture
def make_client():
    """A real SDK client on a fake network. `reply(body)` returns a dict to send as the
    JSON answer, a string to send as is, a (stop_reason, text) pair, an HTTP status, or
    ("tool_use", {"name": ..., "input": ...})."""

    def make(reply):
        def handle(request):
            body = json.loads(request.content)
            answer = reply(body)
            if isinstance(answer, int):
                error = {"type": "error", "error": {"type": "api_error", "message": "failed"}}
                return httpx2.Response(answer, json=error)
            stop_reason = "end_turn"
            if isinstance(answer, tuple):
                stop_reason, answer = answer
            if stop_reason == "tool_use":
                blocks = [{"type": "tool_use", "id": "toolu_test", **answer}]
            else:
                text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
                blocks = [{"type": "text", "text": text}]
            return httpx2.Response(
                200,
                json={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": [
                        {"type": "thinking", "thinking": "", "signature": "x"},
                        *blocks,
                    ],
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1000, "output_tokens": 200},
                },
            )

        return Anthropic(
            api_key="test-key",
            max_retries=0,
            http_client=DefaultHttpxClient(transport=httpx2.MockTransport(handle)),
        )

    return make


@pytest.fixture
def feedback():
    def make(source_id, text="The app is slow", source="Careem"):
        return FeedbackItem(
            source_id=source_id, source=source, language=detect_language(text), raw_text=text
        )

    return make


@pytest.fixture
def extracted():
    """The dict a model would return for one item."""

    def make(source_id, **changes):
        return {
            "source_id": source_id,
            "theme": "Performance & speed",
            "secondary_themes": [],
            "severity": "Medium",
            "feature_area": "App",
            "quotes": ["app is slow"],
            "sentiment": "negative",
            "is_noise": False,
            **changes,
        }

    return make
