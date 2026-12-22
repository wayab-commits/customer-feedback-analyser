import json

import pytest
from pydantic import ValidationError

from src.config import ROOT
from src.schemas import (
    Citation,
    NotApprovedError,
    Severity,
    Theme,
    TicketDraft,
    TicketStatus,
    parse_extraction_batch,
)


def item(source_id="FB-001", **changes):
    return {
        "source_id": source_id,
        "theme": "Delivery & order delays",
        "secondary_themes": [],
        "severity": "Medium",
        "feature_area": "Delivery",
        "quotes": ["arrived 50 minutes late"],
        "sentiment": "negative",
        "is_noise": False,
        **changes,
    }


def parse(*items, expected=("FB-001",)):
    return parse_extraction_batch(json.dumps({"items": list(items)}), expected)


def test_taxonomy_covers_every_golden_label():
    cases = json.loads((ROOT / "evals/golden_dataset.json").read_text(encoding="utf-8"))["cases"]
    labels = {label for case in cases for label in case["expected_theme"].split("; ")}
    assert labels <= {theme.value for theme in Theme}
    assert len(Theme) == 20


@pytest.mark.parametrize(
    "quote",
    [
        "arrived 50 minutes late",
        "الطلب وصل متأخر ساعة كاملة",
        "تجربة سيئة جداً",  # has a diacritic
        "price range filter بيرجع listings أغلى بكتير",
    ],
    ids=["english", "arabic", "arabic-diacritic", "mixed"],
)
@pytest.mark.parametrize("ensure_ascii", [True, False])
def test_valid_item_keeps_the_quote_unchanged(quote, ensure_ascii):
    raw = json.dumps({"items": [item(quotes=[quote])]}, ensure_ascii=ensure_ascii)
    result = parse_extraction_batch(raw, ["FB-001"])
    assert result.items[0].quotes == [quote]
    assert result.failures == [] and result.retry_ids == []


def test_noise_item_may_have_no_quotes():
    noise = item(theme="Spam / non-product noise", quotes=[], is_noise=True)
    assert parse(noise).items[0].is_noise is True


@pytest.mark.parametrize("field", [k for k in item() if k != "source_id"])
def test_missing_field_is_rejected(field):
    bad = item()
    del bad[field]
    result = parse(bad)
    assert result.items == [] and result.retry_ids == ["FB-001"]
    assert result.failures[0].source_id == "FB-001"
    assert field in result.failures[0].reason


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("severity", "Urgent"),
        ("severity", "high"),
        ("theme", "Pricing"),
        ("secondary_themes", ["Pricing"]),
        ("quotes", [""]),
        ("quotes", ["  "]),
        ("quotes", "not a list"),
        ("is_noise", "no"),
        ("frequency", 12),  # the model may not supply counts
    ],
)
def test_invalid_value_is_rejected(field, value):
    result = parse(item(**{field: value}))
    assert result.items == [] and result.retry_ids == ["FB-001"]
    assert field in result.failures[0].reason


@pytest.mark.parametrize("raw", ["", "Here is the JSON:", '{"items": [', "[]", '{"items": {}}', "null"])
def test_malformed_response_retries_the_whole_batch(raw):
    result = parse_extraction_batch(raw, ["FB-001", "FB-002"])
    assert result.items == [] and result.retry_ids == ["FB-001", "FB-002"]
    assert len(result.failures) == 1


def test_one_bad_item_does_not_lose_the_good_ones():
    result = parse(item("FB-002", severity="Urgent"), item(), expected=("FB-001", "FB-002"))
    assert [i.source_id for i in result.items] == ["FB-001"]
    assert result.retry_ids == ["FB-002"]


def test_missing_id_is_reported():
    result = parse(item(), expected=("FB-001", "FB-002"))
    assert result.retry_ids == ["FB-002"]
    assert result.failures[0].reason == "missing from response"


def test_unrequested_id_is_rejected():
    result = parse(item(), item("FB-999"))
    assert [i.source_id for i in result.items] == ["FB-001"]
    assert result.failures[0].source_id == "FB-999"
    assert result.retry_ids == []


def test_repeated_id_is_ambiguous_so_both_are_rejected():
    result = parse(item(), item(severity="High"))
    assert result.items == [] and result.retry_ids == ["FB-001"]
    assert len(result.failures) == 1


@pytest.mark.parametrize("entry", [None, "text", {}, item(source_id=7)])
def test_entry_without_a_usable_id_is_reported(entry):
    result = parse(entry)
    assert result.items == [] and result.retry_ids == ["FB-001"]
    assert result.failures[0].source_id is None


@pytest.fixture
def draft():
    return TicketDraft(
        title="Reduce late deliveries",
        severity=Severity.MEDIUM,
        priority="P2",
        affected_volume=3,
        impact="Customers receive cold food",
        citations=[Citation(source_id="FB-001", quote="arrived 50 minutes late", verified=True)],
        acceptance_criteria=["Late orders trigger an alert"],
    )


def test_only_an_approved_ticket_can_be_exported(draft):
    for blocked in (draft, draft.reject()):
        with pytest.raises(NotApprovedError):
            blocked.require_approved()
    draft.approve().require_approved()


def test_edit_after_approval_needs_verification_and_approval_again(draft):
    edited = draft.approve().edit(title="New title")
    assert edited.title == "New title"
    assert edited.status is TicketStatus.PENDING
    assert not edited.citations[0].verified
    with pytest.raises(NotApprovedError):
        edited.require_approved()
    with pytest.raises(ValueError, match="verified"):
        edited.approve()


def test_ticket_without_quotes_cannot_be_approved(draft):
    with pytest.raises(ValueError, match="quote"):
        draft.model_copy(update={"citations": []}).approve()


def test_edit_cannot_bypass_the_gate_or_validation(draft):
    with pytest.raises(ValueError, match="approve"):
        draft.edit(status="approved")
    with pytest.raises(ValidationError):
        draft.edit(severity="Urgent")
    with pytest.raises(ValidationError):
        draft.status = TicketStatus.APPROVED


def test_rejected_ticket_must_be_edited_before_approval(draft):
    with pytest.raises(ValueError, match="already rejected"):
        draft.reject().approve()
    assert draft.reject().edit().status is TicketStatus.PENDING
