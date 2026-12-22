"""Drive the real app page with a fake network and fake embeddings."""
import json
import shutil
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT
from src.telemetry import RunLog

PRESET_NAMES = ["UAE marketplace", "B2B SaaS"]


@pytest.fixture
def app(monkeypatch, settings, tmp_path, make_client, extracted):
    owner = {"settings": replace(settings, api_key="owner-key"), "keys": [], "fail": None}

    def reply(body):
        if owner["fail"]:
            return owner["fail"]
        payload = json.loads(body["messages"][0]["content"])
        if "tools" in body:
            proposal = {"title": "Fix it", "impact": "It hurts.", "acceptance_criteria": ["It works"]}
            return ("tool_use", {"name": "draft_issue", "input": proposal})
        if isinstance(payload, dict):
            first = payload["feedback"][0]
            citation = {"source_id": first["source_id"], "quote": first["raw_text"]}
            return {"answer": "It is slow.", "citations": [citation], "insufficient_evidence": False}
        if "source_id" in payload[0]:
            items = [extracted(i["source_id"], quotes=[i["raw_text"]]) for i in payload]
            return {"items": items}
        return {"themes": [{"theme": t["theme"], "summary": "Things are slow."} for t in payload]}

    def client(api_key):
        owner["keys"].append(api_key)
        return make_client(reply)

    monkeypatch.setattr("src.config.get_settings", lambda: owner["settings"])
    monkeypatch.setattr("src.telemetry.RunLog", partial(RunLog, directory=tmp_path))
    monkeypatch.setattr("src.clustering.load_model", lambda name: None)
    fake_embed = lambda texts, name: np.eye(len(texts), 64)  # noqa: E731
    monkeypatch.setattr("src.clustering.embed", fake_embed)
    monkeypatch.setattr("src.rag.embed", fake_embed)
    monkeypatch.setattr("anthropic.Anthropic", client)
    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    page.owner = owner
    return page


def click(app, label):
    next(b for b in app.button if b.label == label).click()
    app.run()
    assert not app.exception
    return app


def labels(app):
    return [b.label for b in app.button]


def page_html(app):
    return " ".join(h.proto.body for h in app.get("html"))


def test_first_load_makes_no_call_and_shows_the_synthetic_note(app):
    assert not app.exception and app.owner["keys"] == []
    assert "synthetic test data" in app.sidebar.info[0].value
    assert len(app.tabs) == 5


@pytest.mark.parametrize("preset", PRESET_NAMES)
def test_every_tab_works_with_each_preset(app, preset):
    app.button_group[0].set_value(preset).run()
    click(app, "Generate brief")
    assert {m.label for m in app.metric} == {"Feedback items", "Tokens", "Latency", "Cost"}
    assert "Things are slow." in page_html(app)

    assert not app.code
    click(app, "Format for Slack Morning Brief")
    assert preset in app.code[0].value

    app.text_input[0].set_value("What is slow?")
    click(app, "Ask")
    assert "It is slow." in page_html(app)

    click(app, "Draft issue")
    assert {"Approve", "Edit", "Reject"} <= set(labels(app))
    assert not app.get("download_button")
    click(app, "Approve")
    assert len(app.get("download_button")) == 2
    assert set(app.owner["keys"]) == {"owner-key"}


def test_editing_or_rejecting_removes_the_export(app):
    click(app, "Generate brief")
    click(app, "Draft issue")
    click(app, "Approve")
    click(app, "Edit")
    assert not app.get("download_button")
    next(t for t in app.text_input if t.label == "Title").set_value("A better title")
    click(app, "Save changes")
    assert "A better title" in page_html(app)
    assert not app.get("download_button")
    click(app, "Reject")
    assert not app.get("download_button") and app.error


def test_switching_presets_keeps_results_without_new_calls(app):
    click(app, "Generate brief")
    calls = len(app.owner["keys"])
    app.button_group[0].set_value("B2B SaaS").run()
    assert not app.metric
    app.button_group[0].set_value("UAE marketplace").run()
    assert app.metric and len(app.owner["keys"]) == calls


def test_upload_uses_only_the_visitors_key(app):
    app.button_group[0].set_value("Upload a CSV").run()
    generate = next(b for b in app.button if b.label == "Generate brief")
    assert generate.disabled
    hostile = "<img src=x onerror=alert(1)> is slow"
    app.file_uploader[0].upload("mine.csv", f"raw_text\n{hostile}\n".encode(), "text/csv").run()
    assert next(b for b in app.button if b.label == "Generate brief").disabled
    app.text_input[0].set_value("visitor-key").run()
    click(app, "Generate brief")
    assert app.owner["keys"] == ["visitor-key"]
    assert "<img" not in page_html(app) and "&lt;img" in page_html(app)
    assert app.session_state["spend"] == 0


def test_budget_stops_further_calls(app):
    app.owner["settings"] = replace(app.owner["settings"], session_budget_usd=0.0)
    click(app, "Generate brief")
    assert app.owner["keys"] == [] and "budget" in app.warning[0].value


def test_api_errors_are_shown_without_a_traceback(app):
    app.owner["fail"] = 401
    click(app, "Generate brief")
    assert "rejected" in app.error[0].value and not app.metric


def test_missing_owner_key_is_explained(app):
    app.owner["settings"] = replace(app.owner["settings"], api_key=None)
    click(app, "Generate brief")
    assert "ANTHROPIC_API_KEY" in app.error[0].value


def test_evals_tab_shows_saved_results(app, monkeypatch, tmp_path):
    results = tmp_path / "evals" / "results"
    results.mkdir(parents=True)
    monkeypatch.setattr("src.config.ROOT", tmp_path)
    assert "has not been run" in " ".join(i.value for i in app.run().info)

    info = {"created": "2026-12-22T10:00:00", "runs": 5, "models": {"sonnet": "s", "haiku": "h"}}
    (results / "run_info.json").write_text(json.dumps(info))
    (results / "results.csv").write_text(
        "config,metric,value,display,target,passed\n"
        "A,Cost per 1,0.7,$0.70,< $0.50,False\n"
        "A,Median latency,9,9.0 s,,\n"
    )
    app.run()
    assert not app.exception
    gates, details = (table.value for table in app.table)
    assert gates.iloc[0].to_dict() == {
        "Metric": "Cost per 1", "Target": r"< \$0.50", "A": r"\$0.70 ❌"
    }
    assert details.iloc[0]["A"] == "9.0 s"

    shutil.copytree(results, tmp_path / "after")
    (tmp_path / "after").rename(results / "after")
    app.run()
    assert not app.exception
    assert [s.value for s in app.subheader] == [
        "Hybrid before and after the fixes",
        "Baseline: all models",
    ]
    assert len(app.table) == 4
