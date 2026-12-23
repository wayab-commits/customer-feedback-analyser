# Customer Feedback Analyser

**Turns 100 support tickets and app reviews, in English and Arabic, into a ranked roadmap brief in about 8 seconds, for about 4 cents. Every claim links to a word-for-word customer quote.**

**[Live demo](https://wayab-customer-feedback-analyser.streamlit.app/)** · An AI product management case study by Ayman Abdalla: problem, product, architecture, evals, and what I got wrong along the way.

| Ship gate | Target | First hybrid build | After three fixes |
|---|---|---|---|
| Theme accuracy | ≥ 90% | 97.0% ✅ | 96.8% ✅ |
| Ungrounded quotes shown | < 2% | 0% ✅ | 0% ✅ |
| RAG recall@5 | ≥ 85% | 76.3% ❌ | **93.3% ✅** |
| Cost per 1,000 tickets | < $0.50 | $0.28 ✅ | $0.39 ✅ |
| P95 latency per 100 tickets | < 10 s | 18.7 s ❌ | **8.8 s ✅** |

<sub>40 labeled cases, 10 batches of 100 items per version, run in alternation. Read the [caveats](#caveats) with these numbers. All data is synthetic.</sub>

## The problem

A PM at a UAE marketplace or a B2B SaaS company has hundreds of tickets and reviews, and a roadmap meeting in the morning. Three things make a generic "summarize this" prompt unusable:

- **Trust.** An invented or paraphrased quote in front of leadership ends the tool's credibility.
- **Language.** UAE customers write in English, Arabic, or both in one sentence: `الدفع اتخصم مرتين payment charged twice`. The same complaint should count as the same issue, with the same severity.
- **Priority.** A summary is not a ranking. PMs need frequency × severity, with the evidence attached.

## The product

**[Try the live demo](https://wayab-customer-feedback-analyser.streamlit.app/)**: pick a preset and generate a brief, no sign-in or API key needed. The first load can take a minute. You can also [run it locally](#run-it).

| Tab | What the PM gets |
|---|---|
| **Morning Brief** | Themes ranked by frequency × severity, with quotes, source IDs, tokens, latency and cost |
| **Slack Morning Brief** | The same brief as a copy-ready Slack post |
| **Ask your feedback** | Answers to questions in English or Arabic, with verified citations, or a clear "the feedback does not say" |
| **Draft Jira/Linear Issue** | A complete ticket draft that cannot be exported until a person approves it |
| **Evals & Model Trade-offs** | The benchmark on this page, inside the product |

| Ranked brief | Human approval before export |
|---|---|
| ![Morning Brief for the UAE marketplace preset](docs/images/morning-brief.jpg) | ![Ticket draft waiting for Approve, Edit or Reject](docs/images/ticket-approval.jpg) |

## Architecture

```mermaid
flowchart LR
    CSV[CSV: English, Arabic, mixed] --> E[Local multilingual embeddings<br/>group near-duplicates]
    E --> X[Haiku: theme, severity, quotes<br/>20 parallel calls]
    X --> V{Citation verifier<br/>exact match only}
    V --> B[Code ranks themes<br/>Sonnet writes summaries]
    B --> S[Brief and Slack post]
    B --> T[Sonnet drafts a ticket] --> H{Approve, edit<br/>or reject} --> J[Jira/Linear Markdown or JSON]
    Q[Question] --> R[Embeddings find 20<br/>Haiku picks 5] --> A[Sonnet answers] --> V2{Citation verifier} --> C[Cited answer]
    E --> R
```

Four decisions that shaped it:

1. **The model judges, code counts.** Claude labels items and writes prose. Volumes, scores, ranks, and a ticket's severity and quotes come from code, so the model cannot invent a number.
2. **Quotes must match exactly.** The verifier is a plain substring check. A paraphrase or a translation does not count as a quote.
3. **A person approves every ticket.** Export is blocked in code, not only in the interface. Editing an approved ticket sends it back for approval.
4. **Each model does what it is best value at.** Haiku handles high-volume extraction and reranking. Sonnet writes what people read.

## Choosing the model

I set the ship gates before building, then ran four setups through the real pipeline (5 batches of 100 items each).

| Baseline | Gate | A: Sonnet | B: Sonnet, refined prompt | C1: Haiku | C2: Hybrid |
|---|---|---|---|---|---|
| Theme accuracy | ≥ 90% | 90.0% ✅ | 89.5% ❌ | 96.5% ✅ | 96.5% ✅ |
| Ungrounded quotes shown | < 2% | 0% ✅ | 0% ✅ | 0% ✅ | 0% ✅ |
| RAG recall@5 | ≥ 85% | 76.3% ❌ | 76.3% ❌ | 76.3% ❌ | 76.3% ❌ |
| Cost per 1,000 tickets | < $0.50 | $1.73 ❌ | $1.88 ❌ | $0.09 ✅ | $0.28 ✅ |
| P95 latency per 100 tickets | < 10 s | 18.4 s ❌ | 18.8 s ❌ | 19.2 s ❌ | 20.0 s ❌ |
| Severity accuracy | none | 82.5% | 85.0% | 74.0% | 72.5% |
| Q&A claims supported by sources | none | 98.6% | 98.6% | 81.7% | 98.6% |

**Nothing passed.** I chose the hybrid anyway:

- **All-Sonnet** was the best judge of severity, but cost more than three times the limit.
- **All-Haiku** was the cheapest, but it answered 5 of 8 Arabic questions in English and often turned one report into "several customers".
- **Haiku's lead on themes is misleading.** Sonnet's misses were all tickets with two issues, where it ranked the other labeled theme first. If either theme counts, Sonnet scores 100% and Haiku 99%.

## Three reversals

| What I believed | What the evals showed | What I changed | Result |
|---|---|---|---|
| A more detailed prompt fixes severity differences between languages | It helped Sonnet slightly and made Haiku worse | Went back to the simple prompt, plus three short examples | Severity accuracy 71.8% → 76.8% (Arabic 71% → 87%, mixed 52% → 68%, English unchanged at 76%) |
| Multilingual embeddings are enough for retrieval | The right items were found, but ranked too low: 76% in the top 5, 95% in the top 20 | Haiku reranks 20 candidates down to 5 | Recall@5 76.3% → 93.3% |
| A faster model fixes latency | All-Haiku was no faster. The slowest parallel call and one long summary call set the pace | Smaller batches, no extraction thinking, parallel summaries | P95 18.7 s → 8.8 s |

<sub>"Before" was re-run next to "after", so it differs slightly from C2 in the baseline table.</sub>

**What the fixes cost:**

- About 40% more per ticket, still under the gate.
- Questions take 3.6 s instead of 2.0 s.
- Secondary themes are less precise: 23% correct, down from 39%.
- Near-duplicates agree on their labels 85% of the time, down from 100%.

### Caveats

- **Small test set.** 40 cases, only 7 Arabic and 6 mixed. Small differences are noise. Most of the severity gain comes from dropping my prompt; the effect of the new examples is within noise.
- **Tuned on the same cases.** I chose the fixes after studying failures on this set, so new data may score lower.
- **A model graded the writing.** Sonnet scored the answers and summaries, including its own.
- **The verifier has not caught anything yet.** Quotes were already 100% exact in the benchmark. It is a safety net, not a measured improvement.
- **Latency assumes a good connection.** The benchmark waits when the network is slow.

## Why not fine-tuning?

I ruled it out for v1 because none of the failures was a problem that training fixes.

| The question | The answer here |
|---|---|
| Is the model missing domain knowledge? | No. Theme accuracy is about 97% with a short prompt. |
| What was failing? | Retrieval order, call structure and one bad prompt. All were fixed in code and prompts, without training. |
| Can answers be traced? | With RAG, every answer points to a source ticket that code can check. Knowledge in model weights cannot be checked that way. |
| How often does the task change? | Themes shift with every release. Editing a prompt and re-running the evals takes minutes, not a retraining cycle. |
| Is there enough data? | No. 40 labeled cases can test a model, not train one. |

**What would change my mind:** thousands of PM-corrected severity labels. Severity is the weakest metric (76.8%) and depends on judgment, so it is the first place I would test a small tuned classifier against the prompt.

## Path to production

1. **Measure on real data:** a larger, human-labeled set with more Arabic, held out from prompt work.
2. **Protect customers:** remove personal data before any model call, isolate workspaces, and agree retention terms.
3. **Fit the workflow:** Zendesk, Intercom and app store connectors, and a scheduled daily brief.
4. **Learn from use:** track how often PMs approve, edit or reject drafts, and use the edits as labels.

Left out of v1 on purpose: automatic replies to customers. The user is different, and a mistake reaches a customer directly.

## Run it

Needs Python 3.11 or later (tested on 3.13) and an [Anthropic API key](https://platform.claude.com/).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then add your key
streamlit run app.py
```

```bash
pytest                                  # no key needed
python evals/run_evals.py --estimate    # expected cost of the benchmark
python evals/run_evals.py --configs C2 D --runs 10 --out evals/results/after
```

**Deploy on Streamlit Community Cloud:** choose `app.py` on `main` and Python 3.13, then paste the values from `.env.example` into the app's secrets as TOML, with text in quotes (`MODEL_HAIKU = "claude-haiku-5-5"`). Presets run on the owner's key, capped per browser session. Uploads use the visitor's own key.

| Where to look | |
|---|---|
| [`src/`](src) | Pipeline, citation verifier, RAG and ticket gate |
| [`evals/`](evals) | Golden dataset, benchmark and [findings](evals/results/findings.md) |
| [`evals/results/`](evals/results) | [Baseline](evals/results/results.md), [before and after](evals/results/after/results.md), and every failed case |

**Stack:** Python, Streamlit, Claude (Haiku 5.5 and Sonnet 5.6), sentence-transformers, pydantic, pytest, optional Arize Phoenix tracing. Built with Claude Code.

**Data:** all sample and eval data is synthetic and written for this project. It imitates the style of Careem, Tabby and Property Finder reviews. It is not scraped, not real customer data, and not connected to those companies.
