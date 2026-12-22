import json

import pytest

from src.config import ROOT
from src.ingest import PRESETS, IngestError, detect_language, load_csv
from src.schemas import Language


@pytest.mark.parametrize(("name", "rows"), [("UAE marketplace", 28), ("B2B SaaS", 27)])
def test_presets_load_without_warnings(name, rows):
    result = load_csv(PRESETS[name])
    assert len(result.items) == rows
    assert result.warnings == [] and result.skipped_empty == 0
    assert all(item.date and item.rating for item in result.items)


def test_language_matches_every_golden_label_that_has_letters():
    cases = json.loads((ROOT / "evals/golden_dataset.json").read_text(encoding="utf-8"))["cases"]
    differs = [c["id"] for c in cases if detect_language(c["raw_text"]).value != c["language"]]
    assert differs == ["FB-040"]  # emoji only, labeled mixed
    assert detect_language("👍👍👍") is Language.UNKNOWN


def test_minimal_upload_gets_ids_and_keeps_text_verbatim():
    text = "تجربة  سيئة جداً،\nvery “slow”"
    result = load_csv(f'\ufeff Raw_Text \n"  {text}  "\n""\nN/A\n'.encode())
    assert [i.source_id for i in result.items] == ["ROW-001", "ROW-003"]
    assert result.items[0].raw_text == text
    assert result.items[1].raw_text == "N/A"
    assert result.skipped_empty == 1


def test_bad_optional_values_are_reported_not_fatal():
    result = load_csv(b"id,date,rating,language,raw_text\nA,12/01/2026,9,ar,Too slow\n")
    item = result.items[0]
    assert (item.date, item.rating, item.language) == (None, None, Language.EN)
    assert len(result.warnings) == 3


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"id,text\nA,hello\n", "raw_text"),
        (b"", "raw_text"),
        (b"id,raw_text\nA,one\nA,two\n", "more than once"),
        (b"id,raw_text\nA,late, and cold\n", "more values"),
        (b'raw_text\n"never closed\n', "malformed"),
        (b"raw_text\n\n", "no feedback rows"),
        (b"raw_text\n\xff\xfe\n", "UTF-8"),
        (b"raw_text\none\ntwo\nthree\n", "more than 2"),
    ],
)
def test_unusable_files_are_rejected(data, message):
    with pytest.raises(IngestError, match=message):
        load_csv(data, max_rows=2)
