from __future__ import annotations

import json

import pandas as pd
import pytest

from src.common.errors import InvalidArgumentError
from src.data.analysis import (
    audit_rating_leakage,
    compute_class_balance,
    compute_length_stats,
    compute_top_words,
    compute_variation_sentiment,
    run_data_analysis,
)


def _sample_clean_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "rating": [5, 4, 3, 2, 1, 5],
            "date": ["31-Jul-18"] * 6,
            "variation": ["Black", "White", "Black", "White", "Oak", "Gray"],
            "verified_reviews": [
                "Great speaker love sound",
                "Good value speaker",
                "Works fine overall",
                "Did not work broke fast",
                "Terrible not buy broken",
                "Amazing sound quality speaker",
            ],
            "cleaned_text": [
                "great speaker love sound",
                "good value speaker",
                "works fine overall",
                "did not work broke fast",
                "terrible not buy broken",
                "amazing sound quality speaker",
            ],
            "feedback": [1, 1, 1, 0, 0, 1],
            "char_length": [24, 18, 18, 23, 23, 29],
            "word_count": [4, 3, 3, 5, 4, 4],
        }
    )


def test_class_balance_and_single_class_edge_case() -> None:
    df = _sample_clean_df()
    balance = compute_class_balance(df)
    assert balance.total_rows == 6
    assert balance.positive_count == 4
    assert balance.negative_count == 2
    assert balance.imbalance_ratio == pytest.approx(2.0)

    single = df.loc[df["feedback"] == 1].copy()
    single_balance = compute_class_balance(single)
    assert single_balance.negative_count == 0
    assert single_balance.imbalance_ratio is None


def test_length_stats_and_mwu_pvalue() -> None:
    df = _sample_clean_df()
    overall, by_fb, pvalue = compute_length_stats(df)
    assert overall.count == 6
    assert overall.max_words == 5
    assert set(by_fb.keys()) == {0, 1}
    assert pvalue is not None
    assert 0.0 <= pvalue <= 1.0


def test_rating_leakage_deterministic_and_mixed() -> None:
    df = _sample_clean_df()
    audit = audit_rating_leakage(df)
    assert audit.is_deterministic_leakage is True
    assert audit.perfect_mapping_rate == pytest.approx(1.0)
    assert audit.spearman_rho > 0.7

    mixed = df.copy()
    mixed.loc[0, "feedback"] = 0
    mixed_audit = audit_rating_leakage(mixed)
    assert mixed_audit.is_deterministic_leakage is False
    assert mixed_audit.perfect_mapping_rate < 1.0


def test_variation_sentiment_tie_break_and_validation() -> None:
    df = _sample_clean_df()
    variations = compute_variation_sentiment(df, top_n=4, min_count=1)
    assert [row["variation"] for row in variations] == ["Black", "White", "Gray", "Oak"]

    with pytest.raises(InvalidArgumentError):
        compute_variation_sentiment(df, top_n=0)

    with pytest.raises(InvalidArgumentError):
        compute_variation_sentiment(df, min_count=0)


def test_top_words_and_summary_json_serialization() -> None:
    df = _sample_clean_df()
    top_words = compute_top_words(df, top_n=3)
    assert top_words[1][0] == ("speaker", 3)
    assert top_words[0][0] == ("not", 2)

    summary = run_data_analysis(df, top_n_variations=4, top_n_words=5)
    serialized = json.dumps(summary.to_dict(), allow_nan=False)
    parsed = json.loads(serialized)
    assert parsed["class_balance"]["total_rows"] == 6
    assert parsed["rating_leakage"]["is_deterministic_leakage"] is True
