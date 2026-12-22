### Findings

**No config passes every ship gate.** All four miss retrieval recall and latency. The two Haiku extraction configs meet the cost gate; the Sonnet ones cost more than three times the limit.

**Best candidate: Haiku extraction with Sonnet writing (hybrid).** It costs $0.28 per 1,000 tickets. All-Haiku is cheaper, but it answered 5 of 8 Arabic questions in English, and 82% of its Q&A claims were supported by the sources, against 99% for Sonnet.

#### Top failure patterns

| Config | Main failures |
|---|---|
| A: Sonnet baseline | Picks the other labeled theme on multi-issue cases (all of its theme misses). Rates severity too high in 34 of 200 judgments, such as driver cancellations. |
| B: Sonnet refined | Same theme misses. Fewer severity errors: 30 against 35. |
| C1: Haiku | English answers to Arabic questions. Turns one report into "several". Rates failed exports Medium instead of High. |
| C2: Hybrid | Same severity errors as C1. Summaries sometimes generalize from one report. |

#### Suggested reversals

1. **Do not ship the refined prompt with Haiku.** It helped Sonnet slightly (severity 82.5% to 85.0%). With Haiku, a separate run of the baseline prompt scored 75.0%, against 72.5% and 74.0% refined, and 66.7% against 53.3% on mixed-language cases. The cluster vote made duplicates agree, but sometimes on the wrong label. *Change:* keep the baseline prompt, and define High and Medium with short examples that are not taken from the golden set.
2. **Retrieve 20 items, then let Claude pick 5.** The local embeddings find 76% of relevant items in the top 5, but 95% in the top 20. *Why:* the right items are found, only ranked too low.
3. **Shorten the summary step.** Extraction waits for its slowest call (typically 4 s with Haiku, up to 12 s). Then one call writes every theme summary, which takes another 6 to 9 s. *Change:* summarize themes in parallel, or only the top five, and use smaller extraction batches. A faster model alone does not fix this: all-Haiku was no quicker.

#### Limits

- 40 labeled cases, each run 5 times. One case is worth 2.5 points, and there are only 7 Arabic and 6 mixed cases, so small differences are noise. B misses the theme gate by one judgment in 200.
- P95 from 5 runs is close to the slowest run.
- The Q&A labels are a draft that still needs human review. Sonnet graded the answers and summaries, including its own.
- Zero ungrounded quotes were found even before the verifier, so on this data it is a safety net rather than an improvement.
- All data is synthetic.
