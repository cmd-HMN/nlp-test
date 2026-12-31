from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.common.errors import MissingColumnError

UNIDENTIFIED: str = "Unidentified"

DEFAULT_MISSING_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", "missing", "?"}
)

DEFAULT_BINARY_MAP: dict[str, int] = {
    "0": 0,
    "1": 1,
    "false": 0,
    "true": 1,
    "no": 0,
    "yes": 1,
    "negative": 0,
    "positive": 1,
}


def is_missing_scalar(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in DEFAULT_MISSING_TOKENS
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, (list, tuple, set, dict, np.ndarray, pd.Series, pd.Index, pd.DataFrame)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def as_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        raise MissingColumnError(f"Required column '{col}' not found in DataFrame.")
    column_data = df[col]
    if isinstance(column_data, pd.DataFrame):
        return column_data.iloc[:, 0]
    return column_data


def require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise MissingColumnError(f"Missing required column(s): {', '.join(missing)}")


def to_float(value: Any, default: float = 0.0) -> float:
    if is_missing_scalar(value):
        return default
    if isinstance(value, bool):
        return float(int(value))
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed) or math.isinf(parsed):
        return default
    return parsed


def to_int(value: Any, default: int = 0) -> int:
    if is_missing_scalar(value):
        return default
    if isinstance(value, bool):
        return int(value)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed) or math.isinf(parsed):
        return default
    return int(parsed)
