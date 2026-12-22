#!/usr/bin/env python3
"""Validate evals/golden_dataset.json against the Phase 1 spec.

Checks:
 1. Valid JSON, exactly 40 cases, all 9 schema keys present on every case.
 2. Exact edge-case counts: 10 standard, 8 multi_issue, 10 arabic_mixed, 6 duplicate, 4 sarcastic, 2 spam.
 3. Every expected quote is an EXACT verbatim substring of raw_text (spam/noise may have an empty list).
 4. Every is_duplicate_of references a valid earlier id.

Usage: python evals/validate_golden_dataset.py [path]
"""
import json
import sys
from collections import Counter
from pathlib import Path

KEYS = ["id", "source", "language", "raw_text", "expected_theme", "expected_severity",
        "is_duplicate_of", "expected_quotes", "edge_case_type"]
EXPECTED_COUNTS = {"standard": 10, "multi_issue": 8, "arabic_mixed": 10,
                   "duplicate": 6, "sarcastic": 4, "spam": 2}
SEVERITIES = {"Low", "Medium", "High", "Critical"}
LANGUAGES = {"en", "ar", "mixed"}

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("golden_dataset.json")
errors: list[str] = []

try:
    data = json.loads(path.read_text(encoding="utf-8"))
except Exception as exc:  # noqa: BLE001
    print(f"FAIL: invalid JSON: {exc}")
    sys.exit(1)

cases = data["cases"] if isinstance(data, dict) else data

# 1. count + keys
if len(cases) != 40:
    errors.append(f"expected 40 cases, found {len(cases)}")
for c in cases:
    missing = [k for k in KEYS if k not in c]
    extra = [k for k in c if k not in KEYS]
    if missing or extra:
        errors.append(f"{c.get('id')}: missing={missing} extra={extra}")
    if c.get("expected_severity") not in SEVERITIES:
        errors.append(f"{c.get('id')}: bad severity {c.get('expected_severity')!r}")
    if c.get("language") not in LANGUAGES:
        errors.append(f"{c.get('id')}: bad language {c.get('language')!r}")
ids = [c.get("id") for c in cases]
if len(set(ids)) != len(ids):
    errors.append("duplicate ids found")

# 2. category counts
counts = Counter(c.get("edge_case_type") for c in cases)
if dict(counts) != EXPECTED_COUNTS:
    errors.append(f"edge_case_type counts mismatch: {dict(counts)}")

# 3. verbatim quotes
quote_total = 0
quote_ok = 0
for c in cases:
    quotes = c.get("expected_quotes")
    if not isinstance(quotes, list):
        errors.append(f"{c.get('id')}: expected_quotes is not a list")
        continue
    if not quotes and c.get("edge_case_type") not in {"spam", "sarcastic"}:
        errors.append(f"{c.get('id')}: empty expected_quotes on a non-noise case")
    for q in quotes:
        quote_total += 1
        if isinstance(q, str) and q and q in c.get("raw_text", ""):
            quote_ok += 1
        else:
            errors.append(f"{c.get('id')}: quote not a verbatim substring: {q!r}")

# 4. duplicate references
position = {c.get("id"): i for i, c in enumerate(cases)}
dup_refs = 0
for i, c in enumerate(cases):
    ref = c.get("is_duplicate_of")
    if c.get("edge_case_type") == "duplicate" and not ref:
        errors.append(f"{c.get('id')}: duplicate case without is_duplicate_of")
    if ref is None:
        continue
    dup_refs += 1
    if ref not in position:
        errors.append(f"{c.get('id')}: is_duplicate_of unknown id {ref!r}")
    elif position[ref] >= i:
        errors.append(f"{c.get('id')}: is_duplicate_of {ref!r} is not an earlier case")
    elif ref == c.get("id"):
        errors.append(f"{c.get('id')}: is_duplicate_of points to itself")

print(f"cases: {len(cases)}")
print("edge_case_type counts:", dict(counts))
print(f"language counts: {dict(Counter(c.get('language') for c in cases))}")
print(f"source counts: {dict(Counter(c.get('source') for c in cases))}")
print(f"verbatim quotes: {quote_ok}/{quote_total} exact substring matches")
print(f"is_duplicate_of references checked: {dup_refs}")
if errors:
    print("FAIL")
    for e in errors:
        print(" -", e)
    sys.exit(1)
print("PASS: all checks passed")
