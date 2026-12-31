from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.base import clone

from src.common.errors import InvalidArgumentError, MissingColumnError, TransformError
from src.preprocess import (
    ReviewTextCleaner,
    load_splits,
    prepare_text_column,
    save_splits,
    stratified_train_test_split,
)


def _sample_df(n_pos: int = 16, n_neg: int = 4) -> pd.DataFrame:
    rows = []
    for idx in range(n_pos):
        rows.append(
            {
                "verified_reviews": f"Great speaker number {idx}!",
                "cleaned_text": f"great speaker number {idx}",
                "feedback": 1,
            }
        )
    for idx in range(n_neg):
        rows.append(
            {
                "verified_reviews": f"Didn't work item {idx}, don't buy!",
                "cleaned_text": f"did not work item {idx} not buy",
                "feedback": 0,
            }
        )
    return pd.DataFrame(rows)


def test_review_text_cleaner_inputs_clone_and_joblib(tmp_path: Path) -> None:
    df = pd.DataFrame({"verified_reviews": ["Didn't work, don't buy!", "<b>Great</b> sound!"]})
    snapshot = df.copy(deep=True)

    cleaner = ReviewTextCleaner(text_column="verified_reviews")
    cloned = clone(cleaner)
    assert isinstance(cloned, ReviewTextCleaner)
    assert cloned.text_column == "verified_reviews"

    out_df = cleaner.fit_transform(df)
    pd.testing.assert_frame_equal(df, snapshot)
    assert "not work" in out_df[0]
    assert "not buy" in out_df[0]
    assert out_df[1] == "great sound"

    out_series = cleaner.transform(df["verified_reviews"])
    assert out_series == out_df

    out_list = cleaner.transform(["Won't connect", "Love it"])
    assert "not connect" in out_list[0]

    prepared = prepare_text_column(df)
    pd.testing.assert_frame_equal(df, snapshot)
    assert "cleaned_text" in prepared.columns

    saved = tmp_path / "cleaner.joblib"
    joblib.dump(cleaner, saved)
    reloaded = joblib.load(saved)
    assert reloaded.transform(["Didn't work"]) == cleaner.transform(["Didn't work"])


def test_review_text_cleaner_error_cases() -> None:
    df = pd.DataFrame({"verified_reviews": ["Good"]})
    with pytest.raises(InvalidArgumentError):
        ReviewTextCleaner().transform(df)

    with pytest.raises(MissingColumnError):
        ReviewTextCleaner(text_column="missing").transform(df)

    with pytest.raises(TransformError):
        ReviewTextCleaner().transform("raw scalar string")

    with pytest.raises(TransformError):
        ReviewTextCleaner().transform(12345)


def test_stratified_split_determinism_parity_and_errors(tmp_path: Path) -> None:
    df = _sample_df(n_pos=40, n_neg=10)
    train_a, test_a, summary_a = stratified_train_test_split(df, test_size=0.2, random_state=42)
    train_b, test_b, summary_b = stratified_train_test_split(df, test_size=0.2, random_state=42)

    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(test_a, test_b)
    assert summary_a.to_dict() == summary_b.to_dict()
    assert summary_a.train_rows == 40
    assert summary_a.test_rows == 10
    assert summary_a.train_positive_rate == pytest.approx(0.8)
    assert summary_a.test_positive_rate == pytest.approx(0.8)

    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    save_splits(train_a, test_a, train_path=train_path, test_path=test_path)
    loaded_train, loaded_test = load_splits(train_path=train_path, test_path=test_path)
    pd.testing.assert_frame_equal(loaded_train, train_a)
    pd.testing.assert_frame_equal(loaded_test, test_a)

    with pytest.raises(InvalidArgumentError):
        stratified_train_test_split(df, test_size=1.0)

    with pytest.raises(InvalidArgumentError):
        stratified_train_test_split(df, random_state=-1)

    one_neg = _sample_df(n_pos=10, n_neg=1)
    with pytest.raises(TransformError):
        stratified_train_test_split(one_neg, test_size=0.2)
