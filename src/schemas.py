"""Data contracts shared by the pipeline, the UI and the evals.

The model returns judgments and quotes (`ExtractedItem`). Code computes counts,
scores, ranks, language and verification, so the model cannot invent a volume number.
"""
from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from collections.abc import Sequence
from enum import Enum
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    StrictBool,
    ValidationError,
)


def _not_blank(value: str) -> str:
    # Matters most for quotes: "" is a substring of every text, so a blank quote
    # would pass the citation verifier.
    if not value.strip():
        raise ValueError("must not be blank")
    return value


NonBlank = Annotated[str, AfterValidator(_not_blank)]


class Theme(str, Enum):
    DELIVERY = "Delivery & order delays"
    DRIVER_CANCELLATIONS = "Driver cancellations"
    MISSING_ITEMS = "Missing or wrong items"
    PAYMENTS = "Payments & checkout failures"
    FEES_REFUNDS = "Fees & refunds"
    LOGIN = "Login & account access"
    BUGS = "Bugs & app crashes"
    PERFORMANCE = "Performance & speed"
    SEARCH = "Search & filters"
    OUTDATED_LISTINGS = "Outdated or inaccurate listings"
    MISLEADING_LISTINGS = "Misleading listing details"
    AGENTS = "Agent responsiveness"
    SUPPORT = "Customer support"
    NOTIFICATIONS = "Notifications & alerts"
    ONBOARDING = "Onboarding & setup"
    INTEGRATIONS = "Integrations"
    PROMOTIONS = "Promotions & discounts"
    USABILITY = "UI & usability"
    UNCLEAR = "Unclear / general feedback"
    NOISE = "Spam / non-product noise"


class Severity(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"


class Language(str, Enum):
    EN = "en"
    AR = "ar"
    MIXED = "mixed"
    UNKNOWN = "unknown"  # no Arabic or Latin letters, e.g. emoji only


class Sentiment(str, Enum):
    """Underlying sentiment: a sarcastic complaint is negative."""

    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"
    MIXED = "mixed"


class TicketStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Step 1: ingest ---------------------------------------------------------


class FeedbackItem(_Model):
    source_id: NonBlank
    date: dt.date | None = None
    source: str = ""
    language: Language
    rating: int | None = Field(default=None, ge=1, le=5)
    raw_text: NonBlank  # quotes are checked against exactly this text


# --- Step 3: extraction -----------------------------------------------------


class ExtractedItem(_Model):
    """What the model returns for one feedback item. Every field is required."""

    source_id: NonBlank
    theme: Theme
    secondary_themes: list[Theme]
    severity: Severity
    feature_area: str
    quotes: list[NonBlank]
    sentiment: Sentiment
    is_noise: StrictBool


class ExtractionBatch(_Model):
    """Output schema for one extraction call."""

    items: list[ExtractedItem]


class ExtractedFeedback(ExtractedItem):
    """An extracted item plus the fields that code adds."""

    language: Language
    cluster_id: int


class ParseFailure(_Model):
    source_id: str | None  # None when the failure cannot be tied to one item
    reason: str


class BatchParseResult(_Model):
    items: list[ExtractedItem]
    failures: list[ParseFailure]
    retry_ids: list[str]  # requested IDs that have no valid item, in request order


def _describe(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'item'}: {e['msg']}" for e in error.errors()
    )


def parse_extraction_batch(raw: str, expected_ids: Sequence[str]) -> BatchParseResult:
    """Validate one model response against the IDs that were sent.

    Never raises on bad model output. Valid items are kept, and every requested ID
    without one is listed in `retry_ids`, so nothing is dropped silently.
    """
    expected = list(dict.fromkeys(expected_ids))

    def reject_all(reason: str) -> BatchParseResult:
        return BatchParseResult(
            items=[],
            failures=[ParseFailure(source_id=None, reason=reason)],
            retry_ids=expected,
        )

    try:
        payload: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        return reject_all(f"malformed JSON: {exc}")
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return reject_all('expected a JSON object with an "items" list')

    entries = payload["items"]
    entry_ids = [e.get("source_id") if isinstance(e, dict) else None for e in entries]
    id_counts = Counter(i for i in entry_ids if isinstance(i, str))
    failures: list[ParseFailure] = []
    valid: dict[str, ExtractedItem] = {}

    for source_id, count in id_counts.items():
        if source_id not in expected:
            failures.append(ParseFailure(source_id=source_id, reason="ID was not requested"))
        elif count > 1:
            # Two answers for one ID: neither can be trusted.
            failures.append(ParseFailure(source_id=source_id, reason="ID returned more than once"))

    for entry, source_id in zip(entries, entry_ids):
        if isinstance(source_id, str) and (source_id not in expected or id_counts[source_id] > 1):
            continue
        try:
            item = ExtractedItem.model_validate(entry)
        except ValidationError as exc:
            known_id = source_id if isinstance(source_id, str) else None
            failures.append(ParseFailure(source_id=known_id, reason=_describe(exc)))
        else:
            valid[item.source_id] = item

    failures += [
        ParseFailure(source_id=i, reason="missing from response")
        for i in expected
        if i not in id_counts
    ]
    return BatchParseResult(
        items=[valid[i] for i in expected if i in valid],
        failures=failures,
        retry_ids=[i for i in expected if i not in valid],
    )


# --- Steps 4 and 5: brief and citations --------------------------------------


class Citation(_Model):
    source_id: NonBlank
    quote: NonBlank
    verified: bool = False  # only citation_verifier.py may set this to True


class BriefTheme(_Model):
    rank: PositiveInt
    theme: Theme
    summary: str
    frequency: PositiveInt  # all items, duplicates included
    unique_issues: PositiveInt  # near-duplicate clusters
    severity_counts: dict[Severity, NonNegativeInt]
    priority_score: NonNegativeFloat
    citations: list[Citation]
    source_ids: list[str]


class MorningBrief(_Model):
    title: str
    dataset: str
    generated_at: dt.datetime
    total_items: NonNegativeInt
    noise_items: NonNegativeInt
    praise_items: NonNegativeInt
    failed_ids: list[str]  # items the model could not process, even after a retry
    themes: list[BriefTheme]
    dropped_quotes: list[Citation]
    run_id: str


# --- Step 6: RAG answers and ticket drafts ------------------------------------


class RagAnswer(_Model):
    question: NonBlank
    language: Language
    answer: str
    citations: list[Citation]
    retrieved_ids: list[str]
    insufficient_evidence: bool
    dropped_quotes: list[Citation]


class NotApprovedError(RuntimeError):
    """A ticket was used without the human approval it needs."""


class TicketDraft(_Model):
    """A Jira/Linear draft. Instances are immutable: each action returns a new draft."""

    title: NonBlank
    severity: Severity
    priority: NonBlank
    affected_volume: NonNegativeInt
    impact: str
    citations: list[Citation]
    acceptance_criteria: list[NonBlank]
    status: TicketStatus = TicketStatus.PENDING

    def _with_status(self, status: TicketStatus) -> TicketDraft:
        if self.status is not TicketStatus.PENDING:
            raise ValueError(f"ticket is already {self.status.value}; edit it to reopen")
        return self.model_copy(update={"status": status})

    def approve(self) -> TicketDraft:
        if not self.citations or not all(c.verified for c in self.citations):
            raise ValueError("every ticket needs at least one quote, and all must be verified")
        return self._with_status(TicketStatus.APPROVED)

    def reject(self) -> TicketDraft:
        return self._with_status(TicketStatus.REJECTED)

    def edit(self, **changes: Any) -> TicketDraft:
        """Apply human edits. The result is pending and its quotes must be re-verified."""
        if "status" in changes:
            raise ValueError("use approve() or reject() to change the status")
        edited = TicketDraft.model_validate({**self.model_dump(), **changes})
        return edited.model_copy(
            update={
                "status": TicketStatus.PENDING,
                "citations": [c.model_copy(update={"verified": False}) for c in edited.citations],
            }
        )

    def require_approved(self) -> None:
        """Every export path must call this first."""
        if self.status is not TicketStatus.APPROVED:
            raise NotApprovedError(f"ticket is {self.status.value}; approve it before export")
