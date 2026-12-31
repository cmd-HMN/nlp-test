from __future__ import annotations

import io
import os
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pandas as pd

from src.common.errors import (
    EmptyDataError,
    InputNotFoundError,
    MalformedDataError,
    ReportWriteError,
)
from src.common.io import ensure_dir, load_csv, write_csv
from src.common.text import clean_text_series
from src.common.validation import UNIDENTIFIED, as_series, is_missing_scalar, require_columns

KAGGLE_DATASET_URL: str = (
    "https://www.kaggle.com/api/v1/datasets/download/dhruvlotia/amazon-review-sentiment-analysis"
)

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "rating",
    "date",
    "variation",
    "verified_reviews",
    "feedback",
)

CLEAN_COLUMNS: tuple[str, ...] = (
    "rating",
    "date",
    "variation",
    "verified_reviews",
    "cleaned_text",
    "feedback",
    "char_length",
    "word_count",
)

DEFAULT_RAW_PATH: Path = Path("data/raw/amazon_reviews.csv")
DEFAULT_CLEAN_PATH: Path = Path("data/clean/reviews_clean.csv")


@dataclass(frozen=True)
class CleaningEntry:
    step: str
    issue: str
    action: str
    rows_affected: int


@dataclass
class CleaningAudit:
    entries: list[CleaningEntry] = field(default_factory=list)

    def add(self, step: str, issue: str, action: str, rows_affected: int) -> None:
        self.entries.append(
            CleaningEntry(
                step=step,
                issue=issue,
                action=action,
                rows_affected=int(rows_affected),
            )
        )

    def to_dataframe(self) -> pd.DataFrame:
        if not self.entries:
            return pd.DataFrame(columns=["step", "issue", "action", "rows_affected"])
        return pd.DataFrame(
            [
                {
                    "step": entry.step,
                    "issue": entry.issue,
                    "action": entry.action,
                    "rows_affected": entry.rows_affected,
                }
                for entry in self.entries
            ]
        )


@dataclass(frozen=True)
class CleaningResult:
    data: pd.DataFrame
    audit: CleaningAudit
    rows_before: int
    rows_after: int
    dropped_blank: int
    dropped_invalid: int
    dropped_duplicates: int
    positive_count: int
    negative_count: int
    memory_mb_before: float
    memory_mb_after: float


def _is_unsafe_zip_member(member_name: str) -> bool:
    if not member_name or member_name.startswith(("/", "\\")):
        return True
    posix_parts = PurePosixPath(member_name).parts
    windows_parts = PureWindowsPath(member_name).parts
    if ".." in posix_parts or ".." in windows_parts:
        return True
    return bool(PurePosixPath(member_name).is_absolute() or PureWindowsPath(member_name).is_absolute())


def _select_csv_member(archive: zipfile.ZipFile) -> zipfile.ZipInfo:
    csv_members: list[zipfile.ZipInfo] = []
    for info in archive.infolist():
        if _is_unsafe_zip_member(info.filename):
            raise MalformedDataError(f"Unsafe ZIP archive member path detected: '{info.filename}'")
        if not info.is_dir() and info.filename.lower().endswith(".csv"):
            csv_members.append(info)
    if not csv_members:
        raise MalformedDataError("Downloaded ZIP archive contains no CSV files.")
    for info in csv_members:
        if PurePosixPath(info.filename).name.lower() == "amazon_reviews.csv":
            return info
    return min(csv_members, key=lambda item: item.filename)


def _write_bytes_atomic(payload: bytes, target: Path) -> Path:
    ensure_dir(target.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
        os.replace(tmp_path, target)
        return target
    except OSError as exc:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise ReportWriteError(f"Failed to write dataset to '{target}': {exc}") from exc


def download_raw_dataset(
    output_path: str | Path = DEFAULT_RAW_PATH,
    *,
    url: str = KAGGLE_DATASET_URL,
    force: bool = False,
    timeout: int = 60,
    opener: Callable[..., Any] | None = None,
) -> Path:
    target = Path(output_path)
    if target.exists() and not force:
        return target
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    fetch = opener or urllib.request.urlopen
    try:
        with fetch(request, timeout=timeout) as response:
            archive_bytes = bytes(response.read())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise InputNotFoundError(f"Failed to download dataset from '{url}': {exc}") from exc
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            selected = _select_csv_member(archive)
            csv_bytes = archive.read(selected)
    except zipfile.BadZipFile as exc:
        raise MalformedDataError(f"Downloaded payload is not a valid ZIP archive: {exc}") from exc
    return _write_bytes_atomic(csv_bytes, target)


def load_raw_reviews(path: str | Path = DEFAULT_RAW_PATH) -> pd.DataFrame:
    return load_csv(path, required_columns=REQUIRED_RAW_COLUMNS)


def _normalize_text_column(series: pd.Series) -> pd.Series:
    cleaned: list[str | None] = []
    for item in series.tolist():
        if is_missing_scalar(item):
            cleaned.append(None)
        else:
            stripped = str(item).strip()
            cleaned.append(stripped if stripped else None)
    return pd.Series(cleaned, index=series.index, name=series.name, dtype="object")


def clean_reviews_dataset(df: pd.DataFrame) -> CleaningResult:
    require_columns(df, REQUIRED_RAW_COLUMNS)
    if df.empty:
        raise EmptyDataError("Input reviews DataFrame is empty.")

    working = df.copy(deep=True)
    rows_before = len(working)
    memory_mb_before = float(working.memory_usage(deep=True).sum() / (1024 * 1024))
    audit = CleaningAudit()

    for col in ("variation", "date"):
        normalized = _normalize_text_column(as_series(working, col))
        missing_count = int(normalized.isna().sum())
        working[col] = normalized.fillna(UNIDENTIFIED)
        if missing_count > 0:
            audit.add(
                step="1_normalize_strings",
                issue=f"Missing or blank '{col}' values",
                action=f"Filled with '{UNIDENTIFIED}'",
                rows_affected=missing_count,
            )

    normalized_reviews = _normalize_text_column(as_series(working, "verified_reviews"))
    working["verified_reviews"] = normalized_reviews
    missing_review_mask = normalized_reviews.isna()
    dropped_missing_review = int(missing_review_mask.sum())
    if dropped_missing_review > 0:
        working = working.loc[~missing_review_mask].copy()
        audit.add(
            step="1_normalize_strings",
            issue="Missing or whitespace-only 'verified_reviews'",
            action="Dropped rows with blank raw review text",
            rows_affected=dropped_missing_review,
        )

    rating_numeric = pd.Series(
        pd.to_numeric(as_series(working, "rating"), errors="coerce"),
        index=working.index,
        dtype="float64",
    )
    feedback_numeric = pd.Series(
        pd.to_numeric(as_series(working, "feedback"), errors="coerce"),
        index=working.index,
        dtype="float64",
    )
    working["rating"] = rating_numeric
    working["feedback"] = feedback_numeric

    valid_rating = rating_numeric.notna() & rating_numeric.between(1, 5) & ((rating_numeric % 1) == 0)
    valid_feedback = feedback_numeric.isin({0.0, 1.0})
    invalid_mask = ~(valid_rating & valid_feedback)
    dropped_invalid = int(invalid_mask.sum())
    if dropped_invalid > 0:
        working = working.loc[~invalid_mask].copy()
        audit.add(
            step="3_validate_ranges",
            issue="Invalid 'rating' outside [1, 5] or 'feedback' outside {0, 1}",
            action="Dropped rows failing numeric range validation",
            rows_affected=dropped_invalid,
        )

    before_dedup = len(working)
    working = working.drop_duplicates(subset=list(REQUIRED_RAW_COLUMNS), keep="first").copy()
    dropped_duplicates = int(before_dedup - len(working))
    if dropped_duplicates > 0:
        audit.add(
            step="4_deduplicate_and_clean",
            issue="Exact duplicate review records across raw columns",
            action="Retained first occurrence and dropped duplicates",
            rows_affected=dropped_duplicates,
        )

    cleaned_series = clean_text_series(as_series(working, "verified_reviews"))
    working["cleaned_text"] = cleaned_series
    empty_clean_mask = cleaned_series.astype(str).str.len() == 0
    dropped_empty_clean = int(empty_clean_mask.sum())
    if dropped_empty_clean > 0:
        working = working.loc[~empty_clean_mask].copy()
        audit.add(
            step="4_deduplicate_and_clean",
            issue="Reviews reduced to empty text after NLP cleaning",
            action="Dropped punctuation-only or stopword-only reviews",
            rows_affected=dropped_empty_clean,
        )

    if working.empty:
        raise EmptyDataError("No usable review rows remain after cleaning.")

    working["char_length"] = as_series(working, "verified_reviews").astype(str).str.len()
    working["word_count"] = as_series(working, "cleaned_text").astype(str).str.split().str.len()

    working["rating"] = as_series(working, "rating").astype("int8")
    working["feedback"] = as_series(working, "feedback").astype("int8")
    working["variation"] = as_series(working, "variation").astype("category")
    working["char_length"] = as_series(working, "char_length").astype("int32")
    working["word_count"] = as_series(working, "word_count").astype("int16")

    cleaned_df = working.loc[:, list(CLEAN_COLUMNS)].reset_index(drop=True)
    rows_after = len(cleaned_df)
    dropped_blank = dropped_missing_review + dropped_empty_clean
    feedback_final = as_series(cleaned_df, "feedback")
    positive_count = int((feedback_final == 1).sum())
    negative_count = int((feedback_final == 0).sum())
    memory_mb_after = float(cleaned_df.memory_usage(deep=True).sum() / (1024 * 1024))

    audit.add(
        step="5_cast_dtypes",
        issue="Compact analytical schema and memory footprint",
        action="Cast rating/feedback/counts and categorical variation",
        rows_affected=rows_after,
    )

    return CleaningResult(
        data=cleaned_df,
        audit=audit,
        rows_before=rows_before,
        rows_after=rows_after,
        dropped_blank=dropped_blank,
        dropped_invalid=dropped_invalid,
        dropped_duplicates=dropped_duplicates,
        positive_count=positive_count,
        negative_count=negative_count,
        memory_mb_before=memory_mb_before,
        memory_mb_after=memory_mb_after,
    )


def run_cleaning_pipeline(
    raw_path: str | Path = DEFAULT_RAW_PATH,
    clean_path: str | Path = DEFAULT_CLEAN_PATH,
    *,
    download_if_missing: bool = False,
) -> CleaningResult:
    raw_target = Path(raw_path)
    if not raw_target.exists() and download_if_missing:
        download_raw_dataset(raw_target)
    raw_df = load_raw_reviews(raw_target)
    result = clean_reviews_dataset(raw_df)
    write_csv(result.data, clean_path)
    return result
