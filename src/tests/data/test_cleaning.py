from __future__ import annotations

import io
import urllib.error
import zipfile
from pathlib import Path
from typing import Any, Self

import pandas as pd
import pytest

from src.common.errors import EmptyDataError, InputNotFoundError, MalformedDataError
from src.common.validation import UNIDENTIFIED
from src.data import (
    CLEAN_COLUMNS,
    clean_reviews_dataset,
    download_raw_dataset,
    run_cleaning_pipeline,
)


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        return None


def _build_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def test_download_raw_dataset_extracts_csv_safely(tmp_path: Path) -> None:
    csv_payload = b"rating,date,variation,verified_reviews,feedback\n5,31-Jul-18,Black,Great device!,1\n"
    zip_bytes = _build_zip_bytes({"amazon_reviews.csv": csv_payload})

    def _opener(request: Any, timeout: int = 60) -> _FakeResponse:
        return _FakeResponse(zip_bytes)

    target = tmp_path / "raw" / "amazon_reviews.csv"
    out = download_raw_dataset(target, opener=_opener)
    assert out == target
    assert target.read_bytes() == csv_payload


def test_download_raw_dataset_rejects_zip_slip_and_errors(tmp_path: Path) -> None:
    zip_slip = _build_zip_bytes({"../evil.csv": b"a,b\n1,2\n"})

    def _slip_opener(request: Any, timeout: int = 60) -> _FakeResponse:
        return _FakeResponse(zip_slip)

    with pytest.raises(MalformedDataError, match="Unsafe ZIP"):
        download_raw_dataset(tmp_path / "out.csv", opener=_slip_opener)

    def _bad_zip_opener(request: Any, timeout: int = 60) -> _FakeResponse:
        return _FakeResponse(b"not-a-zip")

    with pytest.raises(MalformedDataError, match="valid ZIP"):
        download_raw_dataset(tmp_path / "bad.csv", opener=_bad_zip_opener)

    def _url_error_opener(request: Any, timeout: int = 60) -> _FakeResponse:
        raise urllib.error.URLError("offline")

    with pytest.raises(InputNotFoundError, match="Failed to download"):
        download_raw_dataset(tmp_path / "offline.csv", opener=_url_error_opener)


def test_clean_reviews_dataset_accounting_negation_and_immutability() -> None:
    raw = pd.DataFrame(
        {
            "rating": [5, 5, 1, 6, 4, 2, 3],
            "date": ["31-Jul-18", "31-Jul-18", None, "30-Jul-18", "29-Jul-18", "28-Jul-18", "27-Jul-18"],
            "variation": [" Black ", " Black ", "", "White", "White", "Oak", "Gray"],
            "verified_reviews": [
                "Great speaker, love it!",
                "Great speaker, love it!",
                "Didn't work, don't buy!",
                "Bad rating row",
                "   ",
                "!!! ??? 123",
                "Solid value for price",
            ],
            "feedback": [1, 1, 0, 1, 1, 0, 1],
        }
    )
    snapshot = raw.copy(deep=True)
    result = clean_reviews_dataset(raw)

    pd.testing.assert_frame_equal(raw, snapshot)
    assert tuple(result.data.columns) == CLEAN_COLUMNS
    assert result.rows_before == 7
    assert result.dropped_blank == 2
    assert result.dropped_invalid == 1
    assert result.dropped_duplicates == 1
    assert result.rows_after == 3
    assert (
        result.rows_before
        - result.dropped_blank
        - result.dropped_invalid
        - result.dropped_duplicates
        == result.rows_after
    )
    assert result.positive_count == 2
    assert result.negative_count == 1
    assert UNIDENTIFIED in result.data["variation"].astype(str).tolist()
    assert UNIDENTIFIED in result.data["date"].astype(str).tolist()

    neg_row = result.data.loc[result.data["feedback"] == 0, "cleaned_text"].iloc[0]
    assert "not work" in neg_row
    assert "not buy" in neg_row

    audit_df = result.audit.to_dataframe()
    assert not audit_df.empty
    assert list(audit_df.columns) == ["step", "issue", "action", "rows_affected"]


def test_clean_reviews_dataset_empty_after_cleaning_raises() -> None:
    raw = pd.DataFrame(
        {
            "rating": [5, 1],
            "date": ["31-Jul-18", "30-Jul-18"],
            "variation": ["Black", "White"],
            "verified_reviews": ["   ", "!!! 123"],
            "feedback": [1, 0],
        }
    )
    with pytest.raises(EmptyDataError):
        clean_reviews_dataset(raw)


def test_run_cleaning_pipeline_writes_clean_csv(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.csv"
    clean_path = tmp_path / "clean.csv"
    raw_df = pd.DataFrame(
        {
            "rating": [5, 1],
            "date": ["31-Jul-18", "30-Jul-18"],
            "variation": ["Black", "White"],
            "verified_reviews": ["Love this Echo!", "Wouldn't connect at all"],
            "feedback": [1, 0],
        }
    )
    raw_df.to_csv(raw_path, index=False)

    result = run_cleaning_pipeline(raw_path, clean_path)
    assert clean_path.exists()
    assert result.rows_after == 2
    loaded = pd.read_csv(clean_path)
    assert len(loaded) == 2
