from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.common import (
    EXIT_CODE_TABLE,
    EXIT_SUCCESS,
    EXIT_UNEXPECTED,
    NEGATION_TOKENS,
    STOP_WORDS,
    AnalysisError,
    EmptyDataError,
    InputNotFoundError,
    InvalidArgumentError,
    MalformedDataError,
    MissingColumnError,
    PipelineError,
    ReportWriteError,
    TransformError,
    as_series,
    clean_review_text,
    clean_text_series,
    format_cli_error,
    is_missing_scalar,
    require_columns,
    to_float,
    to_int,
)


def test_exit_codes_and_table_complete() -> None:
    expected_codes = (0, 2, 3, 4, 5, 6, 7, 8, 9, 99)
    assert tuple(entry[0] for entry in EXIT_CODE_TABLE) == expected_codes
    assert EXIT_SUCCESS == 0
    assert EXIT_UNEXPECTED == 99
    assert InvalidArgumentError("bad arg").exit_code == 2
    assert InputNotFoundError("missing").exit_code == 3
    assert EmptyDataError("empty").exit_code == 4
    assert MalformedDataError("bad csv").exit_code == 5
    assert MissingColumnError("no col").exit_code == 6
    assert AnalysisError("failed").exit_code == 7
    assert ReportWriteError("write fail").exit_code == 8
    assert TransformError("transform fail").exit_code == 9
    override = PipelineError("custom   spacing\nerror", exit_code=42)
    assert override.exit_code == 42
    assert override.message == "custom spacing error"


def test_format_cli_error() -> None:
    err = MissingColumnError("Missing   column   'reviewText'")
    assert format_cli_error(err) == "[MissingColumnError code=6] Missing column 'reviewText'"


def test_validation_helpers() -> None:
    df = pd.DataFrame({"reviewText": ["Great"], "overall": [5]})
    require_columns(df, ["reviewText", "overall"])
    assert as_series(df, "reviewText").tolist() == ["Great"]

    with pytest.raises(MissingColumnError, match="missing_col"):
        require_columns(df, ["reviewText", "missing_col"])

    with pytest.raises(MissingColumnError, match="missing_col"):
        as_series(df, "missing_col")

    assert is_missing_scalar(None)
    assert is_missing_scalar(np.nan)
    assert is_missing_scalar("N/A")
    assert not is_missing_scalar("good")
    assert to_float("3.5") == 3.5
    assert to_float("bad", default=-1.0) == -1.0
    assert to_int("7") == 7
    assert to_int(np.nan, default=4) == 4


def test_clean_review_text_negation_and_contractions() -> None:
    assert NEGATION_TOKENS.isdisjoint(STOP_WORDS)
    cleaned = clean_review_text("Didn't work, don't buy!")
    assert "not work" in cleaned
    assert "not buy" in cleaned

    curly = clean_review_text("Won\u2019t last, can\u2019t recommend — never buying again.")
    assert "not" in curly
    assert "cannot recommend" in curly
    assert "never buying" in curly


def test_clean_review_text_strips_html_urls_and_handles_missing() -> None:
    raw = "<p>Check https://example.com/item and www.shop.test/123 for <b>GREAT</b> deals!!!</p>"
    cleaned = clean_review_text(raw)
    assert "http" not in cleaned
    assert "www" not in cleaned
    assert "<b>" not in cleaned
    assert "great" in cleaned
    assert "deals" in cleaned

    assert clean_review_text(None) == ""
    assert clean_review_text(np.nan) == ""
    assert clean_review_text(pd.NA) == ""
    assert clean_review_text("   ") == ""


def test_clean_text_series_does_not_mutate_input() -> None:
    original = pd.Series(["Didn't work!", None, "<b>Great</b> product"], name="reviewText")
    snapshot = original.copy(deep=True)
    result = clean_text_series(original)

    pd.testing.assert_series_equal(original, snapshot)
    assert result.name == "reviewText"
    assert result.tolist() == ["did not work", "", "great product"]
