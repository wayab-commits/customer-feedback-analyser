# Starter prompts for Claude Code

Open a terminal in this folder, run `claude`, then paste these prompts one at a time. Use **Plan Mode** (Shift+Tab twice) for each one, review the plan, then approve it.

## Prompt 1 — Explore & Plan the scaffold (Plan Mode)

```
Read CLAUDE.md, docs/spec.md, data/README.md, both CSVs in data/, and evals/golden_dataset.json. Do not write any code yet.

Then, in Plan Mode, propose:
1. The repo scaffold from CLAUDE.md section 6 (folders, empty modules, requirements.txt, src/config.py reading model IDs, prices and thresholds from env).
2. The pydantic schemas for extracted feedback items, the Morning Brief, RAG answers and the Jira/Linear ticket draft.
3. How you will load the CSVs and detect language (en / ar / mixed).
4. Any open questions or risks you see (for example Arabic normalization, duplicate clustering threshold, Streamlit caching of the embedding model).

Do not modify evals/golden_dataset.json. Wait for my approval before creating files.
```

## Prompt 2 — Core pipeline + citation verifier + tests

```
Implement the approved scaffold and the core pipeline:
1. src/ingest.py — load and normalize CSV rows, detect language, keep source IDs.
2. src/clustering.py — local multilingual embeddings (EMBEDDING_MODEL, default paraphrase-multilingual-MiniLM-L12-v2) and near-duplicate clustering that keeps cluster volume.
3. src/extraction.py — Claude structured JSON extraction per item with schema validation; model ID from config.
4. src/brief.py — merge themes, rank by frequency × severity, build the Morning Roadmap Brief.
5. src/citation_verifier.py — assert every quote is an EXACT substring of its cited source (quote in source_text); return verified quotes and a list of failures.
6. src/telemetry.py — log input/output tokens, latency and estimated cost for every model call to runs/ as JSONL.

Write pytest tests for the citation verifier (exact match passes; paraphrase, translation and wrong source_id fail; Arabic and mixed cases) and for the schema parser (valid JSON passes; missing fields, bad severity and malformed JSON are handled).
Run pytest and python evals/validate_golden_dataset.py, show me the results, then stop for review before committing.
```

## Prompt 3 — Streamlit UI with RAG, Slack brief, and human-in-the-loop ticket draft

```
Build app.py in Streamlit with these tabs:
1. Morning Brief — choose a preset (UAE marketplace or B2B SaaS) or upload a CSV; show themes ranked by frequency × severity with expandable verbatim quotes and source IDs; show tokens, latency and cost for the run.
2. Slack Morning Brief — a 1-click "Format for Slack Morning Brief" button that shows a preview of the Slack mrkdwn post in a copy block.
3. Ask your feedback (RAG) — ask in English or Arabic; retrieve top-k feedback items with the local multilingual embeddings; answer with verbatim citations that pass the citation verifier.
4. Draft Jira/Linear Issue — for a selected theme, draft Title, Severity/Priority, Affected Volume/Impact, Verbatim Cited Quotes and Draft Acceptance Criteria; show Approve / Edit / Reject buttons; only after Approve allow download as Jira/Linear Markdown or JSON. Nothing is exported without approval.
5. Evals & Model Trade-offs — placeholder for the eval results table for now.

Add a small note in the sidebar that all sample data is synthetic test data. Keep the UI simple and clean. Run the app locally, check each tab with both presets, and stop for my review.
```

## Prompt 4 — Eval runner (Sonnet vs. Haiku vs. Hybrid) + Arize Phoenix

```
Build evals/run_evals.py:
1. Load evals/golden_dataset.json read-only (never modify it).
2. Run three configs: A = Sonnet baseline; B = Sonnet + refined prompt + citation verifier; C = Haiku, or Hybrid (Haiku extraction + Sonnet synthesis). Model IDs from MODEL_SONNET and MODEL_HAIKU.
3. Compute Theme Accuracy, Verbatim Citation Grounding %, duplicate-cluster handling, RAG Faithfulness & Recall@5, cost per 1,000 tickets and P95 latency; compare against the ship gates in CLAUDE.md.
4. Save a results table (CSV + Markdown) and per-case failures for error analysis, and fill the in-app Evals & Model Trade-offs tab from it.
5. Optionally wire Arize Phoenix tracing when ENABLE_PHOENIX=true (local, free).

Before running, estimate the API cost. Then run the benchmarks, list the top failure patterns per config, and suggest 2–3 reversals (what failed, what to change, why). Do not change the golden dataset.
```
