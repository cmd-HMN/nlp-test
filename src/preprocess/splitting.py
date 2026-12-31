from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.common.errors import EmptyDataError, InvalidArgumentError, TransformError
from src.common.io import load_csv, write_csv
from src.common.validation import as_series, require_columns

DEFAULT_TEST_SIZE: float = 0.2
DEFAULT_RANDOM_STATE: int = 42
DEFAULT_TEXT_COL: str = "cleaned_text"
DEFAULT_TARGET_COL: str = "feedback"
DEFAULT_CLEAN_PATH: Path = Path("data/clean/reviews_clean.csv")
DEFAULT_TRAIN_PATH: Path = Path("data/splits/train.csv")
DEFAULT_TEST_PATH: Path = Path("data/splits/test.csv")


@dataclass(frozen=True)
class SplitSummary:
    total_rows: int
    train_rows: int
    test_rows: int
    test_size: float
    random_state: int
    train_positive_rate: float
    test_positive_rate: float
    train_counts: dict[int, int]
    test_counts: dict[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
            "test_size": self.test_size,
            "random_state": self.random_state,
            "train_positive_rate": self.train_positive_rate,
            "test_positive_rate": self.test_positive_rate,
            "train_counts": {str(k): v for k, v in self.train_counts.items()},
            "test_counts": {str(k): v for k, v in self.test_counts.items()},
        }


def _class_counts(series: pd.Series) -> dict[int, int]:
    return {
        0: int((series == 0).sum()),
        1: int((series == 1).sum()),
    }


def stratified_train_test_split(
    df: pd.DataFrame,
    *,
    target_col: str = DEFAULT_TARGET_COL,
    text_col: str = DEFAULT_TEXT_COL,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, SplitSummary]:
    if df.empty:
        raise EmptyDataError("Cannot split an empty DataFrame.")
    require_columns(df, [text_col, target_col])
    if not (0.0 < test_size < 1.0):
        raise InvalidArgumentError(f"test_size must be strictly between 0 and 1, got {test_size}.")
    if random_state < 0:
        raise InvalidArgumentError(f"random_state must be >= 0, got {random_state}.")

    target = as_series(df, target_col).astype(int)
    counts = target.value_counts()
    if len(counts) < 2:
        raise TransformError("Stratified split requires at least 2 distinct target classes.")
    if int(counts.min()) < 2:
        raise TransformError("Stratified split requires at least 2 samples per target class.")

    try:
        train_part, test_part = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=target,
        )
    except ValueError as exc:
        raise TransformError(f"Stratified train/test split failed: {exc}") from exc

    train_df = pd.DataFrame(train_part).reset_index(drop=True).copy(deep=True)
    test_df = pd.DataFrame(test_part).reset_index(drop=True).copy(deep=True)

    train_target = as_series(train_df, target_col).astype(int)
    test_target = as_series(test_df, target_col).astype(int)
    train_counts = _class_counts(train_target)
    test_counts = _class_counts(test_target)

    summary = SplitSummary(
        total_rows=len(df),
        train_rows=len(train_df),
        test_rows=len(test_df),
        test_size=test_size,
        random_state=random_state,
        train_positive_rate=train_counts[1] / len(train_df),
        test_positive_rate=test_counts[1] / len(test_df),
        train_counts=train_counts,
        test_counts=test_counts,
    )
    return train_df, test_df, summary


def save_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    train_path: str | Path = DEFAULT_TRAIN_PATH,
    test_path: str | Path = DEFAULT_TEST_PATH,
) -> tuple[Path, Path]:
    return write_csv(train_df, train_path), write_csv(test_df, test_path)


def load_splits(
    *,
    train_path: str | Path = DEFAULT_TRAIN_PATH,
    test_path: str | Path = DEFAULT_TEST_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_csv(train_path), load_csv(test_path)
