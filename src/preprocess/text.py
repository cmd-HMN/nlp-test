from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.common.errors import InvalidArgumentError, TransformError
from src.common.text import clean_review_text, clean_text_series
from src.common.validation import as_series


class ReviewTextCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, text_column: str | None = None) -> None:
        self.text_column = text_column

    def fit(self, X: Any, y: Any = None) -> Self:
        return self

    def transform(self, X: Any) -> list[str]:
        if isinstance(X, pd.DataFrame):
            if self.text_column is None:
                raise InvalidArgumentError("text_column must be provided when transforming a DataFrame.")
            series = as_series(X, self.text_column)
            return [str(item) for item in clean_text_series(series).tolist()]
        if isinstance(X, pd.Series):
            return [str(item) for item in clean_text_series(X).tolist()]
        if isinstance(X, np.ndarray):
            return [clean_review_text(item) for item in X.ravel().tolist()]
        if isinstance(X, (str, bytes, bytearray)):
            raise TransformError(
                "ReviewTextCleaner.transform expects a sequence or Series of texts, not a scalar string."
            )
        if isinstance(X, Sequence):
            return [clean_review_text(item) for item in X]
        raise TransformError(f"Unsupported input type for ReviewTextCleaner.transform: {type(X).__name__}")


def prepare_text_column(
    df: pd.DataFrame,
    *,
    source_col: str = "verified_reviews",
    target_col: str = "cleaned_text",
) -> pd.DataFrame:
    source_series = as_series(df, source_col)
    copied = df.copy(deep=True)
    copied[target_col] = clean_text_series(source_series)
    return copied
