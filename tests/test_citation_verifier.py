import json

import pytest

from src.citation_verifier import verify_citations
from src.config import ROOT
from src.schemas import Citation

SOURCES = {
    "EN": "My food order arrived 50 minutes late and the fries were completely cold.",
    "AR": "الطلب وصل متأخر ساعة كاملة والأكل كان بارد. تجربة سيئة جداً.",
    "MIX": "دفعت القسط on time بس انخصم مني late fee، وكلمت الدعم وما حدا رد.",
}


def check(source_id, quote):
    return verify_citations([Citation(source_id=source_id, quote=quote)], SOURCES)


@pytest.mark.parametrize(
    ("source_id", "quote"),
    [
        ("EN", "arrived 50 minutes late"),
        ("EN", SOURCES["EN"]),
        ("AR", "الطلب وصل متأخر ساعة كاملة"),
        ("AR", "تجربة سيئة جداً"),
        ("AR", "تجربة سيئة جدا"),  # stops just before the final diacritic: still a substring
        ("MIX", "انخصم مني late fee"),
        ("MIX", "late fee، وكلمت الدعم"),
    ],
)
def test_exact_quote_passes(source_id, quote):
    result = check(source_id, quote)
    assert [c.quote for c in result.verified] == [quote]
    assert result.verified[0].verified and result.failures == []


@pytest.mark.parametrize(
    ("source_id", "quote"),
    [
        ("EN", "food came 50 minutes late"),  # paraphrase
        ("EN", "Arrived 50 minutes late"),  # case
        ("EN", "arrived  50 minutes late"),  # whitespace
        ("EN", "arrived 50 minutes late ... completely cold"),  # joined spans
        ("EN", "وصل الطلب متأخر ٥٠ دقيقة"),  # translation to Arabic
        ("AR", "The order arrived a full hour late"),  # translation to English
        ("AR", "تجربة سيئة جدا."),  # diacritic removed inside the quote
        ("AR", "الطلب وصل متاخر ساعة كاملة"),  # alef normalized
        ("MIX", "I was charged a late fee"),
        ("MIX", "انخصم مني late fee,"),  # Latin comma instead of Arabic
    ],
)
def test_altered_quote_fails(source_id, quote):
    result = check(source_id, quote)
    assert result.verified == []
    assert "substring" in result.failures[0].reason


def test_real_quote_with_wrong_source_id_fails():
    assert "substring" in check("AR", "arrived 50 minutes late").failures[0].reason
    assert "unknown source" in check("NOPE", "arrived 50 minutes late").failures[0].reason


def test_incoming_verified_flag_is_not_trusted():
    claimed = Citation(source_id="EN", quote="never written", verified=True)
    result = verify_citations([claimed], SOURCES)
    assert result.verified == [] and result.failures[0].citation.verified is False


def test_mixed_results_are_split_and_counted():
    citations = [
        Citation(source_id="EN", quote="completely cold"),
        Citation(source_id="EN", quote="made up"),
    ]
    result = verify_citations(citations, SOURCES)
    assert (len(result.verified), len(result.failures)) == (1, 1)
    assert result.ungrounded_rate == 0.5
    assert verify_citations([], SOURCES).ungrounded_rate == 0


def test_every_golden_quote_passes():
    cases = json.loads((ROOT / "evals/golden_dataset.json").read_text(encoding="utf-8"))["cases"]
    citations = [Citation(source_id=c["id"], quote=q) for c in cases for q in c["expected_quotes"]]
    result = verify_citations(citations, {c["id"]: c["raw_text"] for c in cases})
    assert len(result.verified) == 47 and result.failures == []
