# Weekend AI PM Project — Customer Feedback Analyser (Spec & Eval Plan)

Phase 1 of the weekend build. Drafted Dec 22, 2026 for Ayman's review. Owner: Ayman Abdalla.

## Section 1: 1-Page Mini-PRD

### Purpose

A hiring-signal portfolio piece for **Senior Applied AI PM roles in Dubai and Abu Dhabi**. It is built to prove the five things AI PM interviewers test, following Rohan Varma's *How to Land an AI PM Job* framework:

1. **Problem** — a real, well-framed user problem.  
2. **Product** — a working, clickable product, not a notebook.  
3. **Architecture** — deliberate choices about pipeline steps, retrieval, tools and guardrails.  
4. **Evals** — a golden dataset, clear metrics and a model quality/cost/latency comparison.  
5. **Reversals** — what broke, what changed, and why.

The sixth element is a **2-minute walkthrough** that a hiring manager can watch in one sitting.

### Target user & core job

- **Target user:** A product manager at a B2B SaaS company or a UAE marketplace/consumer app.  
- **Core job:** Turn 100+ unstructured support tickets and app reviews into a **grounded, prioritized morning roadmap brief** that can be trusted, because every claim cites a verbatim source quote.  

### Locked-in v1 scope

1. **One-click presets:** **Careem**, **Tabby** and **Property Finder** (public UAE App Store / Google Play / Trustpilot reviews, about 25% Arabic or mixed Arabic-English), plus a generic **B2B SaaS** support-ticket preset, plus **custom CSV upload**. Live uploads can optionally use a Bring-Your-Own-Key so the demo's API budget stays protected.  
2. **Prioritized Morning Roadmap Brief:** themes ranked by **frequency × severity**, each with verbatim cited quotes and source IDs. Includes a lightweight 1-click "Format for Slack Morning Brief" preview and copy block.  
3. **Programmatic Citation Verifier guardrail:** checks that every quoted complaint exists verbatim in the source text, to eliminate hallucinated or paraphrased quotes.  
4. **RAG Q\&A ("Ask your feedback"):** ask in English or Arabic; retrieve the relevant clustered feedback and answer with verbatim citations.  
5. **Tool-calling \+ Human-in-the-Loop:** a **"Draft Jira/Linear Issue"** tool call with an explicit human **approve / edit / reject** gate before anything is exported. Enriched draft fields: Title, Severity/Priority, Affected Volume/Impact, Verbatim Cited Quotes and Draft Acceptance Criteria; exportable as Jira/Linear Markdown or JSON.  
6. **In-app "Evals & Model Trade-offs" tab:** the Sonnet vs. Haiku vs. Hybrid comparison table plus documented failures and reversals.

### Non-goals for v1

- User accounts and authentication.  
- Billing or paid plans.  
- Live Zendesk / Intercom OAuth connectors.  
- Fine-tuning or training any model.  
- Support/CX individual ticket triage and auto-replies: deliberately parked for v2 (different persona and higher blast radius, since replies go straight to customers).

### Path to Production

- PII detection and redaction before any text reaches a model.  
- Zero-retention API terms with the model provider.  
- Role-based access control (RBAC) and per-workspace data isolation.  
- Native connectors (Zendesk, Intercom, app-store review feeds) and a scheduled daily digest.  
- Deletion controls and data-residency options for enterprise customers.

### Hard ship gates

| Gate | Target |
| :---- | :---- |
| Theme classification accuracy | ≥ 90% |
| Ungrounded / hallucinated quotes | \< 2% |
| RAG retrieval recall@5 | ≥ 85% |
| Cost per 100 tickets (winning config) | \< \$0.05 |
| Latency per 100-ticket batch | \< 10 s |

## Section 2: Architecture, Tech Stack & "Why Not Fine-Tuning"

### Pipeline

1. **Ingest / Normalize** — load preset or uploaded CSV; clean text, detect language (English / Arabic / mixed), assign stable source IDs.  
2. **Embeddings & Vector Clustering / Dedup** — embed each item, cluster near-duplicates so repeated complaints count once per cluster but keep their volume.  
3. **Structured Extraction (JSON schema)** — per item: theme, severity, feature area, verbatim quote, source ID, language.  
4. **Synthesis & Prioritization** — merge themes across clusters and rank by frequency × severity into the Morning Roadmap Brief. A lightweight 1-click "Format for Slack Morning Brief" preview and copy block turns the brief into a Slack-ready post.  
5. **Programmatic Citation Verifier** — string/normalized match of every quote against its source ID; ungrounded quotes are dropped or flagged.  
6. **RAG Retrieval Q\&A \+ Human-in-the-Loop Issue Drafting Tool** — "Ask your feedback" retrieves top-k chunks and answers with citations; "Draft Jira/Linear Issue" proposes a ticket that a human must approve, edit or reject. The draft includes Title, Severity/Priority, Affected Volume/Impact, Verbatim Cited Quotes and Draft Acceptance Criteria, exportable as Jira/Linear Markdown or JSON.

### Tech stack

| Layer | Choice |
| :---- | :---- |
| Build tooling | Claude Code (covered by Claude Max) \+ Cursor |
| Source control | Public GitHub repo under Ayman's account |
| App & UI | Python \+ Streamlit |
| Hosting | Streamlit Community Cloud (free, no sign-in for viewers) |
| Models | Anthropic Claude API — Claude Sonnet vs. Claude Haiku (separate pay-as-you-go API credits, roughly \$5–10 for the weekend) |
| Tracing & evals | Arize Phoenix (free, open source) |

### Why prompting \+ RAG \+ model routing (and not fine-tuning)

- **No stable style shift needed.** The task is extraction, ranking and grounded summarization, which strong instruction-following models already do well with a clear schema and examples.  
- **Themes change fast.** Product issues shift with every release; a fine-tuned model would need retraining, while a prompt, taxonomy and eval set can be updated in minutes.  
- **RAG keeps grounding auditable.** Answers are tied to retrieved source tickets, so the citation verifier can check them; fine-tuning does not give that traceability.  
- **Model routing solves cost and latency** without the training, hosting and maintenance overhead of a custom model. The eval table will show whether Haiku or a hybrid meets the quality bar at lower cost.  

## Section 3: Golden Eval Dataset & Rubric (\~40 Cases, Built Before Coding)

### Case schema (JSON / CSV)

| Field | Description |
| :---- | :---- |
| `id` | Unique case ID (e.g. FB-001) |
| `source` | Preset / origin (Careem, Tabby, Property Finder, B2B SaaS) and source ticket or review ID |
| `language` | en / ar / mixed |
| `raw_text` | Original feedback text |
| `expected_theme` | Human-labeled theme (primary theme; secondary themes for multi-issue cases) |
| `expected_severity` | Low / Medium / High / Critical |
| `is_duplicate_of` | ID of the cluster's canonical case, or empty |
| `expected_quotes` | Verbatim spans that a correct citation may use |
| `edge_case_type` | standard / multi\_issue / arabic\_mixed / duplicate / sarcastic / spam |

### 40-case mix

| Edge case type | Count |
| :---- | :---- |
| Standard English single-issue | 10 |
| Multi-issue tickets | 8 |
| Arabic / mixed Arabic-English UAE reviews | 10 |
| Duplicate / paraphrased clusters | 6 |
| Sarcastic / ambiguous reviews | 4 |
| Spam / non-product noise | 2 |
| **Total** | **40** |

### Metrics & rubric

| Metric | How it is measured | Ship gate |
| :---- | :---- | :---- |
| Theme Accuracy | Predicted theme matches human label / total cases | ≥ 90% |
| Verbatim Citation Grounding % | Quotes found verbatim in the cited source / all quotes | ≥ 98% (i.e. \< 2% ungrounded) |
| RAG Faithfulness & Recall@5 | Answer claims supported by retrieved chunks; relevant items in top 5 retrieved | Recall@5 ≥ 85% |
| Cost per 1,000 tickets | Total tokens × model price, normalized to 1,000 items | \< \$0.50 (i.e. \< \$0.05 per 100\) |
| P95 Latency | 95th percentile end-to-end time per 100-item batch | \< 10 s per 100-ticket batch |

### 3 benchmark configs

- **Config A — Claude Sonnet baseline:** single straightforward prompt, no citation verifier.  
- **Config B — Sonnet \+ refined prompt \+ citation verifier:** prompt improved after inspecting Config A failures, with the verifier guardrail switched on.  
- **Config C — Claude Haiku or Hybrid:** Haiku for everything, or Haiku for extraction \+ Sonnet for synthesis; pick the cheaper one that still passes the ship gates.

## Section 4: Weekend Build & Distribution Checklist

- [ ] **Write `CLAUDE.md` first** — project purpose, scope, stack, ship gates, conventions.  
- [ ] **Explore** — inspect the public UAE reviews and the B2B SaaS sample data; confirm the theme taxonomy.  
- [ ] **Build the 40-case golden eval set** and label it by hand before writing app code.  
- [ ] **Plan** — use Claude Code Plan Mode to design the pipeline, JSON schemas and UI tabs; review the plan before coding.  
- [ ] **Code** — ingest → clustering → extraction → synthesis → citation verifier → RAG Q\&A → Jira/Linear draft tool with human approval → Evals tab.  
- [ ] **Commit** — small, reviewed commits to the public GitHub repo.  
- [ ] **Wire up Arize Phoenix** for traces, token, latency and cost logging.  
- [ ] **Run the 3 benchmarks** (A, B, C) on the 40-case set and fill in the comparison table.  
- [ ] **Document 2–3 reversals** — what failed first, what changed, and why.  
- [ ] **Write the README as an AI PM case study** — Problem → Product → Architecture → Eval Table → Cost/Latency Trade-offs → Reversals → Why Not Fine-Tuning → Path to Production.  
- [ ] **Deploy to Streamlit Community Cloud** and test the live link without sign-in.  

### Open items for Ayman

- Confirm the presets (Careem, Tabby, Property Finder \+ B2B SaaS) and the \~25% Arabic/mixed share.  
- Confirm the ship-gate thresholds.  
- Confirm whether uploads should support Bring-Your-Own-Key.