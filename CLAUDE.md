# CLAUDE.md — Customer Feedback Analyser

Ayman Abdalla's weekend AI PM portfolio project. Read this file before doing anything.

## 1. Project goal

Turn 100+ unstructured support tickets and app reviews into a **grounded, prioritized Morning Roadmap Brief** that a PM at a B2B SaaS company or UAE marketplace can trust, because every claim cites a **verbatim** source quote.

This is a **hiring-signal portfolio piece** for Senior Applied AI PM roles in Dubai / Abu Dhabi. It must prove: problem framing, architecture judgment, real evals, model cost/quality trade-offs, and reversals (what broke and how it was fixed).

Full spec: `docs/spec.md` (exported from the Phase 1 Spec & Eval Plan).

## 2. v1 scope

1. **Presets + upload:** one-click presets `data/sample_uae_marketplace.csv` (Careem / Tabby / Property Finder style, ~25% Arabic/mixed) and `data/sample_b2b_saas.csv`, plus custom CSV upload.
2. **Prioritized Morning Roadmap Brief:** themes ranked by frequency × severity, with verbatim cited quotes and source IDs.
3. **1-click "Format for Slack Morning Brief":** preview of a Slack-ready post (`mrkdwn`) with a copy block.
4. **Programmatic Citation Verifier:** every quote must be an exact substring of its cited source.
5. **RAG Q&A ("Ask your feedback"):** questions in English or Arabic, answers grounded in retrieved feedback with verbatim citations.
6. **Tool-calling + Human-in-the-Loop:** "Draft Jira/Linear Issue" with an explicit **Approve / Edit / Reject** gate before export. Draft fields: **Title, Severity/Priority, Affected Volume/Impact, Verbatim Cited Quotes, Draft Acceptance Criteria**. Export as Jira/Linear **Markdown** or **JSON**.
7. **In-app "Evals & Model Trade-offs" tab:** Sonnet vs. Haiku vs. Hybrid comparison table + documented failures/reversals.

**Non-goals for v1:** auth/accounts, billing, live Zendesk/Intercom OAuth connectors, fine-tuning, and **Support/CX individual ticket triage & auto-replies** (deliberately parked for v2: different persona and higher blast radius).

## 3. Architecture — 6-step pipeline

1. **Ingest / Normalize** — load preset or uploaded CSV (`id,date,source,language,rating,raw_text`); trim whitespace, detect language (`en` / `ar` / `mixed`), keep stable source IDs.
2. **Embeddings & Vector Clustering / Dedup** — embed with the local multilingual model; cluster near-duplicates so repeated complaints count once per cluster but keep their volume.
3. **Structured JSON Extraction** — per item: `theme`, `secondary_themes`, `severity`, `feature_area`, `quotes` (verbatim), `source_id`, `language`, `is_noise`. Validate against a schema (pydantic).
4. **Synthesis & Prioritization + Slack format** — merge themes across clusters, rank by frequency × severity into the Morning Brief; render the Slack `mrkdwn` version.
5. **Programmatic Citation Verifier guardrail** — check every quote in the brief, RAG answers and ticket drafts against its cited source; drop or flag anything that fails.
6. **RAG "Ask your feedback" Q&A + Human-in-the-Loop Jira/Linear Ticket Draft tool** — retrieve top-k items, answer with citations; draft the enriched ticket and wait for Approve / Edit / Reject.

## 4. Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| UI | Streamlit (deploy on Streamlit Community Cloud) |
| LLM | Anthropic Python SDK. Compare Sonnet (e.g. `claude-sonnet-4-5` or the latest Sonnet) vs. Haiku (e.g. `claude-haiku-4-5` or the latest Haiku). **Model IDs come from env/config only** (`MODEL_SONNET`, `MODEL_HAIKU`) — never hard-code them. |
| Embeddings | Local `sentence-transformers` multilingual model, default `paraphrase-multilingual-MiniLM-L12-v2` — handles Arabic + English cross-lingual clustering/RAG with no extra API key. Configurable via `EMBEDDING_MODEL`. |
| Tracing | Arize Phoenix, optional, free local (`ENABLE_PHOENIX=true`) |
| Tests | pytest |

## 5. Hard rules

1. **Never hallucinate quotes.** The citation verifier asserts an **exact substring match**: `quote in source_text`. No fuzzy matching, no paraphrases, no translation counted as a quote. (Optional: a separate display-only normalization for whitespace is allowed only if the exact check still runs and is reported.)
2. **Log tokens, latency and cost on every run** (input/output tokens, wall-clock seconds, estimated USD from the price table in config) to `runs/` as JSONL. `runs/` is git-ignored.
3. **`evals/golden_dataset.json` is ground truth — never modify it** to make results look better. If a label looks wrong, list it for Ayman instead of editing. Run `python evals/validate_golden_dataset.py` to check it.
4. **Write tests** for the citation verifier and the schema parser (`tests/test_citation_verifier.py`, `tests/test_schema_parser.py`), including Arabic and mixed-language cases.
5. **Never commit secrets.** The API key lives in `.env` (git-ignored) or Streamlit secrets. Never print it.
6. **All sample data is synthetic** test data written for this project; keep that note in the README and UI so nothing is presented as scraped company data.
7. **No action without a human.** Ticket drafts and exports only happen after Approve.

## 6. Repo layout

```
.
├── CLAUDE.md
├── STARTER_PROMPTS.md
├── README.md                  # AI PM case study (written at the end)
├── app.py                     # Streamlit entry point
├── requirements.txt
├── .env.example
├── .gitignore
├── src/
│   ├── config.py              # env-driven model IDs, prices, thresholds
│   ├── ingest.py              # step 1
│   ├── clustering.py          # step 2 (embeddings + dedup)
│   ├── extraction.py          # step 3 (structured JSON + schema)
│   ├── brief.py               # step 4 (prioritization + Slack format)
│   ├── citation_verifier.py   # step 5 (exact substring guardrail)
│   ├── rag.py                 # step 6a (Ask your feedback)
│   ├── ticket_draft.py        # step 6b (Jira/Linear draft + export)
│   └── telemetry.py           # tokens / latency / cost logging
├── evals/
│   ├── golden_dataset.json    # 40 cases, ground truth, DO NOT EDIT
│   ├── validate_golden_dataset.py
│   └── run_evals.py           # Sonnet vs Haiku vs Hybrid benchmark
├── data/
│   ├── sample_uae_marketplace.csv
│   ├── sample_b2b_saas.csv
│   └── README.md
├── docs/
│   └── spec.md
└── tests/
    ├── test_citation_verifier.py
    └── test_schema_parser.py
```

## 7. Theme taxonomy (starting point, refine after Explore)

Delivery & order delays · Driver cancellations · Missing or wrong items · Payments & checkout failures · Fees & refunds · Login & account access · Bugs & app crashes · Performance & speed · Search & filters · Outdated or inaccurate listings · Misleading listing details · Agent responsiveness · Customer support · Notifications & alerts · Onboarding & setup · Integrations · Promotions & discounts · UI & usability · Unclear / general feedback · Spam / non-product noise

Severity: Low / Medium / High / Critical.

## 8. Hard ship gates

| Gate | Target |
|---|---|
| Theme classification accuracy | ≥ 90% |
| Ungrounded / hallucinated quotes | < 2% |
| RAG retrieval recall@5 | ≥ 85% |
| Cost per 100 tickets (winning config) | < $0.05 |
| Latency per 100-ticket batch | < 10 s |

Benchmark configs: **A** Sonnet baseline · **B** Sonnet + refined prompt + citation verifier · **C** Haiku or Hybrid (Haiku extraction + Sonnet synthesis).

## 9. How to work: Explore → Plan → Code → Commit

1. **Explore** — read this file, `docs/spec.md`, `data/` and `evals/golden_dataset.json`. Do not write code yet.
2. **Plan** — switch to **Plan Mode** (Shift+Tab twice). Propose the design, file list, schemas and tests; wait for Ayman's approval.
3. **Code** — implement the approved plan in small steps; run `pytest` after each step.
4. **Commit** — review the diff with Ayman, then commit with a clear message. Keep commits small.

Use `STARTER_PROMPTS.md` for the first four prompts.
