# Customer Feedback Analyser — starter kit

Weekend AI PM portfolio project by Ayman Abdalla.

## Quick start

1. Unzip and open this folder in a terminal (or in Cursor), then run `claude`.
2. Copy `.env.example` to `.env` and add your Anthropic API key. `.env` is git-ignored.
3. Check the golden dataset: `python evals/validate_golden_dataset.py`
4. Paste the prompts from `STARTER_PROMPTS.md` one at a time, in Plan Mode.

## What's inside

| Path | What it is |
|---|---|
| `CLAUDE.md` | Project brief for Claude Code: goal, v1 scope, 6-step pipeline, stack, hard rules, layout, ship gates |
| `STARTER_PROMPTS.md` | The first 4 copy-paste Claude Code prompts |
| `evals/golden_dataset.json` | 40-case golden eval set (ground truth, do not edit) |
| `evals/validate_golden_dataset.py` | Checks counts, schema, verbatim quotes and duplicate references |
| `data/sample_uae_marketplace.csv` | UAE marketplace preset (28 rows, 25% Arabic/mixed) |
| `data/sample_b2b_saas.csv` | B2B SaaS preset (27 rows) |
| `docs/spec.md` | Phase 1 Spec & Eval Plan |
| `.env.example`, `.gitignore` | Config template and secret protection |

All sample and eval data is **synthetic realistic test data** written for this project. It is not scraped and not proprietary company data.
