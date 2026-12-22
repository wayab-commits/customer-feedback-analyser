"""Streamlit entry point: streamlit run app.py"""
from __future__ import annotations

import csv
import hashlib
import html
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import anthropic
import streamlit as st

from src.brief import SEVERITY_WEIGHTS, format_slack
from src.clustering import embed, load_model
from src.config import ROOT, ConfigError, get_settings
from src.ingest import PRESETS, IngestError, load_csv
from src.llm import ModelCallFailed
from src.pipeline import run_pipeline
from src.rag import answer_question, rerank, retrieve
from src.schemas import BriefTheme, Citation, Severity, TicketDraft, TicketStatus
from src.telemetry import RunLog, RunTotals
from src.ticket_draft import PRIORITIES, draft_ticket, edit_ticket, to_json, to_markdown
from src.tracing import check_tracing

UPLOAD = "Upload a CSV"
SYNTHETIC_NOTE = "All sample data is synthetic test data written for this project."
EVAL_RESULTS = ROOT / "evals" / "results"
NO_BRIEF = "Generate a brief in the Morning Brief tab first."

st.set_page_config(page_title="Customer Feedback Analyser", page_icon="📋", layout="centered")

try:
    settings = get_settings()
    check_tracing(settings)
except ConfigError as exc:
    st.error(f"Configuration problem: {exc}")
    st.stop()

state = st.session_state
state.setdefault("spend", 0.0)  # USD spent on the app owner's key in this session
state.setdefault("datasets", {})  # finished briefs, so switching datasets is free


# --- Helpers -----------------------------------------------------------------


@st.cache_resource(show_spinner="Loading the embedding model (first run only)...")
def warm_up_embeddings(name: str) -> None:
    load_model(name)


def show_text(text: str) -> None:
    """Plain text in its own direction. Never rendered as Markdown."""
    st.html(f'<p dir="auto" style="margin:0">{html.escape(text)}</p>')


def show_quotes(citations: Sequence[Citation]) -> None:
    for citation in citations:
        st.html(
            '<blockquote dir="auto" style="margin:0;padding-inline-start:0.8rem;'
            'border-inline-start:3px solid #9ca3af;white-space:pre-wrap">'
            f"{html.escape(citation.quote)}</blockquote>"
            f'<small style="opacity:0.7">Source: {html.escape(citation.source_id)}</small>'
        )


def show_usage(totals: RunTotals) -> None:
    st.caption(
        f"{totals.input_tokens + totals.output_tokens:,} tokens · "
        f"{totals.wall_seconds:.1f} s · ${totals.cost_usd:.4f}"
    )


@contextmanager
def model_run(api_key: str | None) -> Iterator[tuple[anthropic.Anthropic, RunLog]]:
    """Give the block a client and run log, count its cost, and show errors in the page.

    `api_key` is a visitor's own key. None means the app owner's key, which is capped.
    """
    if api_key is None and state.spend >= settings.session_budget_usd:
        st.warning("This session has reached its demo budget. Upload a CSV with your own key.")
        st.stop()
    try:
        client = anthropic.Anthropic(api_key=api_key or settings.require_api_key())
    except ConfigError as exc:
        st.error(str(exc))
        st.stop()
    log = RunLog(settings)
    try:
        yield client, log
    except ModelCallFailed as exc:
        st.error(f"{exc}. Please try again.")
    except anthropic.AuthenticationError:
        st.error("The API key was rejected. Check it and try again.")
    except anthropic.APIError as exc:
        st.error(f"The Claude API request failed ({type(exc).__name__}). Please try again.")
    finally:
        if api_key is None:
            state.spend += log.totals().cost_usd


def generate(name: str, data: Any, api_key: str | None) -> dict[str, Any] | None:
    """Run the pipeline. Returns None if it failed; the error is already on the page."""
    try:
        loaded = load_csv(data)
    except IngestError as exc:
        st.error(str(exc))
        return None
    warm_up_embeddings(settings.embedding_model)
    with st.spinner(f"Analysing {len(loaded.items)} feedback items..."), model_run(api_key) as (
        client,
        log,
    ):
        vectors = embed([item.raw_text for item in loaded.items], settings.embedding_model)
        result = run_pipeline(loaded.items, name, client, log, embedder=lambda _: vectors)
        return {
            "loaded": loaded,
            "sources": {item.source_id: item.raw_text for item in loaded.items},
            "vectors": vectors,
            "result": result,
            "api_key": api_key,
            "slack": False,
            "answer": None,
            "tickets": {},
        }
    return None


# --- Tabs --------------------------------------------------------------------


def brief_tab() -> tuple[str, dict[str, Any] | None]:
    """Choose data and show the brief. Returns the dataset key and its results, if any."""
    choice = st.segmented_control(
        "Feedback source", [*PRESETS, UPLOAD], default=next(iter(PRESETS)), required=True
    )
    name, key, data, api_key = choice, choice, PRESETS.get(choice), None
    if choice == UPLOAD:
        upload = st.file_uploader("CSV file", type="csv", help="Only a raw_text column is required.")
        api_key = st.text_input(
            "Your Anthropic API key",
            type="password",
            help="Used for this browser session only. It is never saved or logged.",
        ).strip()
        st.caption("Your feedback is sent to the Claude API. Remove personal data first.")
        if upload:
            name, data = upload.name, upload.getvalue()
            key = f"upload-{hashlib.sha256(data).hexdigest()}"

    ready = data is not None and (choice != UPLOAD or bool(api_key))
    if st.button("Generate brief", type="primary", disabled=not ready):
        dataset = generate(name, data, api_key)
        if dataset:
            state.datasets[key] = dataset

    dataset = state.datasets.get(key)
    if dataset is None:
        return key, None
    brief, totals = dataset["result"].brief, dataset["result"].totals

    st.subheader(f"{brief.title}: {brief.dataset}")
    columns = st.columns(4)
    columns[0].metric("Feedback items", brief.total_items)
    columns[1].metric("Tokens", f"{totals.input_tokens + totals.output_tokens:,}")
    columns[2].metric("Latency", f"{totals.wall_seconds:.1f} s")
    columns[3].metric("Cost", f"${totals.cost_usd:.4f}")

    loaded = dataset["loaded"]
    merged = brief.total_items - len(dataset["result"].clusters)
    st.caption(
        f"Not ranked: {brief.praise_items} praise, {brief.noise_items} noise · "
        f"Near-duplicates: {merged} · Empty rows skipped: {loaded.skipped_empty}"
    )
    if brief.failed_ids:
        st.warning(f"Not analysed: {', '.join(brief.failed_ids)}")
    if loaded.warnings:
        with st.expander(f"{len(loaded.warnings)} data warnings"):
            st.text("\n".join(loaded.warnings))
    if brief.dropped_quotes:
        with st.expander(f"{len(brief.dropped_quotes)} quotes failed verification and were dropped"):
            st.text("\n".join(f"{c.source_id}: {c.quote}" for c in brief.dropped_quotes))

    if not brief.themes:
        st.info("No product issues were found in this feedback.")
    for theme in brief.themes:
        show_theme(theme)
    return key, dataset


def show_theme(theme: BriefTheme) -> None:
    with st.container(border=True):
        st.markdown(f"**{theme.rank}. {theme.theme.value}**")
        levels = sorted(theme.severity_counts, key=SEVERITY_WEIGHTS.get, reverse=True)
        severities = ", ".join(
            f"{theme.severity_counts[s]} {s.value}" for s in levels if theme.severity_counts[s]
        )
        st.caption(
            f"Priority score {theme.priority_score:g} · Reports {theme.frequency} · "
            f"Unique issues {theme.unique_issues} · Severity: {severities}"
        )
        show_text(theme.summary)
        with st.expander(f"Quotes and sources ({len(theme.citations)})"):
            show_quotes(theme.citations)
            st.text(f"All source IDs: {', '.join(theme.source_ids)}")


def slack_tab(dataset: dict[str, Any], is_preset: bool) -> None:
    if st.button("Format for Slack Morning Brief", type="primary"):
        dataset["slack"] = True
    if dataset["slack"]:
        note = "Sample data is synthetic" if is_preset else ""
        st.code(format_slack(dataset["result"].brief, note), language=None, wrap_lines=True)
        st.caption("Copy with the icon in the top right corner. If Slack asks, apply formatting.")


def ask_tab(key: str, dataset: dict[str, Any]) -> None:
    with st.form(f"ask-{key}", border=False):
        question = st.text_input(
            "Question in English or Arabic", placeholder="What goes wrong with payments?"
        ).strip()
        asked = st.form_submit_button("Ask", type="primary")
    if asked and question:
        dataset["answer"] = None
        with st.spinner("Searching the feedback..."), model_run(dataset["api_key"]) as (client, log):
            candidates = retrieve(question, dataset["loaded"].items, dataset["vectors"], settings)
            found = []
            try:
                found = rerank(question, candidates, client, log)
                answer = answer_question(question, found, client, log)
            finally:
                totals = log.finish(items=len(found))
            dataset["answer"] = (answer, totals)
    if not dataset["answer"]:
        return

    answer, totals = dataset["answer"]
    show_text(answer.question)
    with st.container(border=True):
        if answer.insufficient_evidence:
            st.info("The closest feedback does not answer this question.")
        show_text(answer.answer)
        show_quotes(answer.citations)
    if answer.dropped_quotes:
        st.caption(f"{len(answer.dropped_quotes)} citations failed verification and were dropped.")
    with st.expander(f"Retrieved feedback ({len(answer.retrieved_ids)})"):
        show_quotes(
            [Citation(source_id=i, quote=dataset["sources"][i]) for i in answer.retrieved_ids]
        )
    show_usage(totals)


def ticket_tab(key: str, dataset: dict[str, Any]) -> None:
    themes = {t.theme.value: t for t in dataset["result"].brief.themes if t.citations}
    if not themes:
        st.info("No theme has verified quotes to base a ticket on.")
        return
    chosen = st.selectbox("Theme", list(themes), key=f"theme-{key}")
    tickets, widget = dataset["tickets"], f"{key}-{chosen}"

    entry = tickets.get(chosen)
    if st.button("Draft again" if entry else "Draft issue", type="secondary" if entry else "primary"):
        with st.spinner("Drafting..."), model_run(dataset["api_key"]) as (client, log):
            try:
                ticket = draft_ticket(themes[chosen], client, log)
            finally:
                totals = log.finish(items=themes[chosen].frequency)
            tickets[chosen] = {"ticket": ticket, "totals": totals, "editing": False}
            st.rerun()
    if entry is None:
        return

    ticket: TicketDraft = entry["ticket"]
    if entry["editing"]:
        edit_form(entry, dataset["sources"], widget)
        return
    show_ticket(ticket)
    show_usage(entry["totals"])

    pending = ticket.status == TicketStatus.PENDING
    approve, edit, reject = st.columns(3)
    if approve.button("Approve", type="primary", disabled=not pending, width="stretch"):
        entry["ticket"] = ticket.approve()
        st.rerun()
    if edit.button("Edit", width="stretch"):
        entry["editing"] = True
        st.rerun()
    if reject.button("Reject", disabled=not pending, width="stretch"):
        entry["ticket"] = ticket.reject()
        st.rerun()

    if ticket.status == TicketStatus.APPROVED:
        st.success("Approved. You can export this ticket.")
        markdown, as_json = st.columns(2)
        markdown.download_button(
            "Download Markdown", to_markdown(ticket), "ticket.md", "text/markdown", width="stretch"
        )
        as_json.download_button(
            "Download JSON", to_json(ticket), "ticket.json", "application/json", width="stretch"
        )
    elif ticket.status == TicketStatus.REJECTED:
        st.error("Rejected. Edit it or draft again to reopen it.")
    else:
        st.info("Waiting for your decision. Export is available after you approve.")


def show_ticket(ticket: TicketDraft) -> None:
    with st.container(border=True):
        st.caption("Title")
        show_text(ticket.title)
        severity, priority, volume = st.columns(3)
        severity.metric("Severity", ticket.severity.value)
        priority.metric("Priority", ticket.priority)
        volume.metric("Affected volume", ticket.affected_volume, help="Reports in this dataset")
        st.caption("Impact")
        show_text(ticket.impact)
        st.caption("Customer quotes")
        show_quotes(ticket.citations)
        st.caption("Acceptance criteria")
        for criterion in ticket.acceptance_criteria:
            show_text(f"• {criterion}")


def edit_form(entry: dict[str, Any], sources: dict[str, str], widget: str) -> None:
    ticket: TicketDraft = entry["ticket"]
    with st.form(f"edit-{widget}"):
        title = st.text_input("Title", ticket.title)
        levels, priorities = list(Severity), list(PRIORITIES.values())
        severity = st.selectbox(
            "Severity", levels, levels.index(ticket.severity), format_func=lambda s: s.value
        )
        priority = st.selectbox("Priority", priorities, priorities.index(ticket.priority))
        impact = st.text_area("Impact", ticket.impact)
        kept = st.multiselect(
            "Customer quotes to keep",
            range(len(ticket.citations)),
            default=range(len(ticket.citations)),
            format_func=lambda i: f"{ticket.citations[i].source_id}: {ticket.citations[i].quote}",
            help="Quotes can be removed but not reworded.",
        )
        criteria = st.text_area(
            "Acceptance criteria, one per line", "\n".join(ticket.acceptance_criteria), height=160
        )
        save, cancel = st.columns(2)
        saved = save.form_submit_button("Save changes", type="primary", width="stretch")
        cancelled = cancel.form_submit_button("Cancel", width="stretch")
    if saved:
        lines = [line.strip() for line in criteria.splitlines() if line.strip()]
        if not (title.strip() and kept and lines):
            st.error("A ticket needs a title, at least one quote and one acceptance criterion.")
            return
        entry["ticket"] = edit_ticket(
            ticket,
            sources,
            title=title.strip(),
            severity=severity,
            priority=priority,
            impact=impact.strip(),
            citations=[ticket.citations[i] for i in sorted(kept)],
            acceptance_criteria=lines,
        )
    if saved or cancelled:
        entry["editing"] = False
        st.rerun()


def escape_dollars(text: str) -> str:
    """Two dollar signs in one Markdown text would be shown as a formula."""
    return text.replace("$", r"\$")


def show_table(rows: dict[str, dict[str, str]]) -> None:
    st.table([{k: escape_dollars(v) for k, v in row.items()} for row in rows.values()])


def show_benchmark(folder: Path, title: str, note: str) -> None:
    """The ship gates and other metrics that evals/run_evals.py saved in `folder`."""
    info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
    gates: dict[str, dict[str, str]] = {}
    details: dict[str, dict[str, str]] = {}
    with (folder / "results.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            mark = {"True": " ✅", "False": " ❌"}.get(row["passed"], "")
            table = gates if row["target"] else details
            line = table.setdefault(row["metric"], {"Metric": row["metric"]})
            if row["target"]:
                line["Target"] = row["target"]
            line[row["config"]] = row["display"] + mark
    st.subheader(title)
    st.caption(
        f"{note} Run on {info['created'][:10]}, {info['runs']} batches of 100 items per config, "
        f"40 labeled cases. {info['models']['sonnet']} and {info['models']['haiku']}."
    )
    show_table(gates)
    with st.expander("All other metrics"):
        show_table(details)


def evals_tab() -> None:
    if not (EVAL_RESULTS / "results.csv").exists():
        st.info("The benchmark has not been run yet. Run python evals/run_evals.py.")
        return
    after = EVAL_RESULTS / "after"
    if (after / "results.csv").exists():
        show_benchmark(
            after, "Hybrid before and after the fixes", "Both versions ran in alternation."
        )
    show_benchmark(EVAL_RESULTS, "Baseline: all models", "Before the fixes.")
    findings = EVAL_RESULTS / "findings.md"
    if findings.exists():
        st.markdown(escape_dollars(findings.read_text(encoding="utf-8")))


# --- Page --------------------------------------------------------------------

st.title("Customer Feedback Analyser")
st.write("Turn support tickets and reviews into a ranked roadmap brief with verified quotes.")

tabs = st.tabs(
    [
        "Morning Brief",
        "Slack Morning Brief",
        "Ask your feedback",
        "Draft Jira/Linear Issue",
        "Evals & Model Trade-offs",
    ]
)
with tabs[0]:
    dataset_key, current = brief_tab()
with tabs[1]:
    if current:
        slack_tab(current, dataset_key in PRESETS)
    else:
        st.info(NO_BRIEF)
with tabs[2]:
    if current:
        ask_tab(dataset_key, current)
    else:
        st.info(NO_BRIEF)
with tabs[3]:
    if current:
        ticket_tab(dataset_key, current)
    else:
        st.info(NO_BRIEF)
with tabs[4]:
    evals_tab()

# Drawn last so the amount includes this run.
with st.sidebar:
    st.info(SYNTHETIC_NOTE)
    st.caption(f"Extraction: {settings.model_haiku}")
    st.caption(f"Summaries, answers and tickets: {settings.model_sonnet}")
    st.caption(rf"Demo budget used: \${state.spend:.3f} of \${settings.session_budget_usd:.2f}")
