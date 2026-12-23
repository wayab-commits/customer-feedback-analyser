### Findings

**Hybrid with the three fixes passes all five ship gates.** It is the setup the app uses: Haiku extracts and reranks, Sonnet writes. Before the fixes, no config passed.

#### The three reversals

1. **Severity: dropped our own refined prompt.** It was written to fix severity differences between languages, but it made Haiku worse. Going back to the baseline prompt plus three High and Medium examples raised severity accuracy from 71.8% to 76.8%: Arabic from 71% to 87%, mixed from 52% to 68%, English unchanged at 76%. Most of the gain comes from dropping the refined prompt. The baseline prompt alone scored 75.0% in an earlier run, so the effect of the examples is within noise.
2. **Retrieval: the right items were found but ranked too low.** Embeddings now fetch 20 items and Haiku picks 5. Recall@5 rose from 76.3% to 93.3%, close to the 95% that is possible with 20 candidates.
3. **Latency: the slowest call set the pace.** Extraction now sends 20 calls of 5 items with thinking off, and summaries are written in parallel, four themes per call. The median fell from 13.6 s to 8.3 s.

#### What got worse

- **Cost** rose by about 40%, because more calls repeat the instructions.
- **Questions** take 3.6 s instead of 2.0 s, because of the reranking step.
- **Secondary themes** are less precise: 23% are correct, down from 39%.
- **Duplicates** can get different labels again: 85% of pairs agree, down from 100% when a cluster vote forced one label.

#### Still failing after the fixes

- Two questions still miss items, about contract mismatches (Q-13) and courier tracking (Q-20).
- Exports that always fail are still often rated Medium instead of High (FB-004, FB-028, FB-033).
- Broken search is labeled Low but always rated Medium (FB-007, FB-025). These labels are worth a second look.

#### Why not one model for everything

In the baseline run, Sonnet extraction cost more than three times the limit. All-Haiku was cheapest, but it answered 5 of 8 Arabic questions in English, and only 82% of its Q&A claims were supported by the sources.

#### Limits

- 40 labeled cases, 7 Arabic and 6 mixed, so small differences are noise. The fixes were chosen after looking at failures on these same cases, so new data may score lower.
- Recall is measured on only 21 questions. Their labels were drafted by an AI assistant, then reviewed and approved by a person.
- Latency was measured on a good connection. The runner waits when the network is slow, and a slow network would push a run past 10 s.
- Sonnet graded the answers and summaries, including its own.
- All data is synthetic.
