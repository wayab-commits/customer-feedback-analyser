"""Step 5: check that every quote is an exact substring of its cited source.

There is no fuzzy matching, normalization or translation here, on purpose.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from src.schemas import Citation


@dataclass(frozen=True)
class CitationFailure:
    citation: Citation
    reason: str


@dataclass(frozen=True)
class VerificationResult:
    verified: list[Citation]
    failures: list[CitationFailure]

    @property
    def ungrounded_rate(self) -> float:
        total = len(self.verified) + len(self.failures)
        return len(self.failures) / total if total else 0.0


def verify_citations(
    citations: Iterable[Citation], sources: Mapping[str, str]
) -> VerificationResult:
    """Check citations against `sources`, a map of source ID to raw text.

    An incoming `verified` flag is ignored: every citation is checked again.
    """
    verified: list[Citation] = []
    failures: list[CitationFailure] = []
    for citation in citations:
        source_text = sources.get(citation.source_id)
        if source_text is None:
            reason = "unknown source ID"
        elif citation.quote not in source_text:
            reason = "quote is not an exact substring of the source"
        else:
            verified.append(citation.model_copy(update={"verified": True}))
            continue
        failures.append(
            CitationFailure(citation.model_copy(update={"verified": False}), reason)
        )
    return VerificationResult(verified, failures)
