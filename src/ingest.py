"""Step 1: load CSV rows, detect language and keep stable source IDs."""
from __future__ import annotations

import csv
import datetime as dt
import io
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from src.config import ROOT
from src.schemas import FeedbackItem, Language

PRESETS = {
    "UAE marketplace": ROOT / "data" / "sample_uae_marketplace.csv",
    "B2B SaaS": ROOT / "data" / "sample_b2b_saas.csv",
}
DEFAULT_MAX_ROWS = 1000


class IngestError(ValueError):
    """The CSV cannot be used. The message is written for the person who uploaded it."""


@dataclass(frozen=True)
class IngestResult:
    items: list[FeedbackItem]
    skipped_empty: int
    warnings: list[str]


def detect_language(text: str) -> Language:
    """Classify by script. Latin letters count as English, so Arabizi reads as `en`."""
    names = [unicodedata.name(char, "") for char in text if char.isalpha()]
    has_arabic = any("ARABIC" in name for name in names)
    has_latin = any("LATIN" in name for name in names)
    if has_arabic and has_latin:
        return Language.MIXED
    if has_arabic:
        return Language.AR
    return Language.EN if has_latin else Language.UNKNOWN


def _parse_date(value: str) -> dt.date | None:
    return dt.datetime.fromisoformat(value).date() if value else None


def _parse_rating(value: str) -> int | None:
    if not value:
        return None
    rating = float(value)
    if rating not in {1, 2, 3, 4, 5}:
        raise ValueError
    return int(rating)


def load_csv(source: Path | bytes, max_rows: int = DEFAULT_MAX_ROWS) -> IngestResult:
    """Load a preset path or uploaded bytes.

    Only `raw_text` is required. It is stripped at the ends and otherwise left alone,
    because citations are checked against it character by character.
    """
    data = source if isinstance(source, bytes) else source.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise IngestError("The file is not UTF-8. Export it as CSV UTF-8 and try again.") from None

    items: list[FeedbackItem] = []
    warnings: list[str] = []
    seen: set[str] = set()
    skipped = 0
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    try:
        reader.fieldnames = [name.strip().lower() for name in reader.fieldnames or []]
        if "raw_text" not in reader.fieldnames:
            raise IngestError("The file needs a raw_text column.")

        for number, row in enumerate(reader, start=1):
            if None in row:
                # Usually an unquoted comma. Loading it would cut the feedback short.
                raise IngestError(f"Row {number} has more values than the header. Quote its text.")
            values = {name: (value or "").strip() for name, value in row.items()}
            if not values["raw_text"]:
                skipped += 1
                continue
            if len(items) == max_rows:
                raise IngestError(f"The file has more than {max_rows} feedback rows.")

            source_id = values.get("id") or f"ROW-{number:03d}"
            if source_id in seen:
                raise IngestError(f"ID {source_id} is used more than once. IDs must be unique.")
            seen.add(source_id)

            parsed: dict[str, dt.date | int | None] = {}
            for name, parse in (("date", _parse_date), ("rating", _parse_rating)):
                try:
                    parsed[name] = parse(values.get(name, ""))
                except ValueError:
                    parsed[name] = None
                    warnings.append(f"{source_id}: ignored invalid {name}")

            language = detect_language(values["raw_text"])
            labeled = values.get("language", "").lower()
            if labeled and labeled != language.value:
                warnings.append(f"{source_id}: labeled {labeled}, detected {language.value}")

            items.append(
                FeedbackItem(
                    source_id=source_id,
                    source=values.get("source", ""),
                    language=language,
                    raw_text=values["raw_text"],
                    **parsed,
                )
            )
    except csv.Error as exc:
        raise IngestError(f"The CSV is malformed near line {reader.line_num}: {exc}") from None

    if not items:
        raise IngestError("The file has no feedback rows.")
    return IngestResult(items=items, skipped_empty=skipped, warnings=warnings)
