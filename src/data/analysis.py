from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.common.errors import EmptyDataError, InvalidArgumentError
from src.common.validation import as_series, require_columns


@dataclass(frozen=True)
class ClassBalanceSummary:
    total_rows: int
    positive_count: int
    negative_count: int
    positive_rate: float
    negative_rate: float
    imbalance_ratio: float | None


@dataclass(frozen=True)
class LengthGroupStats:
    count: int
    mean_words: float
    median_words: float
    p95_words: float
    max_words: int
    mean_chars: float
    median_chars: float


@dataclass(frozen=True)
class RatingLeakageAudit:
    crosstab: dict[int, dict[int, int]]
    perfect_mapping_rate: float
    spearman_rho: float
    is_deterministic_leakage: bool
    leakage_warning: str


@dataclass(frozen=True)
class DataAuditSummary:
    class_balance: ClassBalanceSummary
    overall_length: LengthGroupStats
    length_by_feedback: dict[int, LengthGroupStats]
    length_mwu_pvalue: float | None
    rating_leakage: RatingLeakageAudit
    top_variations: list[dict[str, Any]]
    top_words_by_class: dict[int, list[tuple[str, int]]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_balance": asdict(self.class_balance),
            "overall_length": asdict(self.overall_length),
            "length_by_feedback": {
                str(label): asdict(group) for label, group in self.length_by_feedback.items()
            },
            "length_mwu_pvalue": self.length_mwu_pvalue,
            "rating_leakage": {
                "crosstab": {
                    str(rating): {str(cls): count for cls, count in counts.items()}
                    for rating, counts in self.rating_leakage.crosstab.items()
                },
                "perfect_mapping_rate": self.rating_leakage.perfect_mapping_rate,
                "spearman_rho": self.rating_leakage.spearman_rho,
                "is_deterministic_leakage": self.rating_leakage.is_deterministic_leakage,
                "leakage_warning": self.rating_leakage.leakage_warning,
            },
            "top_variations": list(self.top_variations),
            "top_words_by_class": {
                str(label): [[word, count] for word, count in words]
                for label, words in self.top_words_by_class.items()
            },
        }


def compute_class_balance(df: pd.DataFrame) -> ClassBalanceSummary:
    require_columns(df, ["feedback"])
    if df.empty:
        raise EmptyDataError("Cannot compute class balance on empty DataFrame.")
    feedback = as_series(df, "feedback")
    total_rows = len(df)
    positive_count = int((feedback == 1).sum())
    negative_count = int((feedback == 0).sum())
    positive_rate = positive_count / total_rows
    negative_rate = negative_count / total_rows
    imbalance_ratio: float | None = None
    if positive_count > 0 and negative_count > 0:
        imbalance_ratio = max(positive_count, negative_count) / min(positive_count, negative_count)
    return ClassBalanceSummary(
        total_rows=total_rows,
        positive_count=positive_count,
        negative_count=negative_count,
        positive_rate=positive_rate,
        negative_rate=negative_rate,
        imbalance_ratio=imbalance_ratio,
    )


def _summarize_length_group(word_counts: pd.Series, char_lengths: pd.Series) -> LengthGroupStats:
    words_arr = word_counts.to_numpy(dtype=float)
    chars_arr = char_lengths.to_numpy(dtype=float)
    return LengthGroupStats(
        count=len(words_arr),
        mean_words=float(np.mean(words_arr)),
        median_words=float(np.median(words_arr)),
        p95_words=float(np.percentile(words_arr, 95)),
        max_words=int(np.max(words_arr)),
        mean_chars=float(np.mean(chars_arr)),
        median_chars=float(np.median(chars_arr)),
    )


def compute_length_stats(
    df: pd.DataFrame,
) -> tuple[LengthGroupStats, dict[int, LengthGroupStats], float | None]:
    require_columns(df, ["feedback", "word_count", "char_length"])
    if df.empty:
        raise EmptyDataError("Cannot compute length stats on empty DataFrame.")
    words = as_series(df, "word_count")
    chars = as_series(df, "char_length")
    feedback = as_series(df, "feedback")
    overall = _summarize_length_group(words, chars)
    by_feedback: dict[int, LengthGroupStats] = {}
    for label in (0, 1):
        mask = feedback == label
        if bool(mask.any()):
            by_feedback[label] = _summarize_length_group(words.loc[mask], chars.loc[mask])
    mwu_pvalue: float | None = None
    if 0 in by_feedback and 1 in by_feedback:
        neg_words = words.loc[feedback == 0].to_numpy(dtype=float)
        pos_words = words.loc[feedback == 1].to_numpy(dtype=float)
        result = stats.mannwhitneyu(neg_words, pos_words, alternative="two-sided")
        raw_pvalue = float(getattr(result, "pvalue", float("nan")))
        mwu_pvalue = raw_pvalue if math.isfinite(raw_pvalue) else None
    return overall, by_feedback, mwu_pvalue


def audit_rating_leakage(df: pd.DataFrame) -> RatingLeakageAudit:
    require_columns(df, ["rating", "feedback"])
    if df.empty:
        raise EmptyDataError("Cannot audit rating leakage on empty DataFrame.")
    rating = as_series(df, "rating").astype(int)
    feedback = as_series(df, "feedback").astype(int)
    crosstab: dict[int, dict[int, int]] = {}
    for rating_value in sorted(int(val) for val in rating.unique().tolist()):
        subset = feedback.loc[rating == rating_value]
        crosstab[rating_value] = {
            0: int((subset == 0).sum()),
            1: int((subset == 1).sum()),
        }
    expected_feedback = (rating >= 3).astype(int)
    perfect_mapping_rate = float((feedback == expected_feedback).mean())
    if rating.nunique() <= 1 or feedback.nunique() <= 1:
        spearman_rho = 0.0
    else:
        corr_result = stats.spearmanr(
            rating.to_numpy(dtype=float),
            feedback.to_numpy(dtype=float),
        )
        raw_rho = float(getattr(corr_result, "statistic", float("nan")))
        spearman_rho = raw_rho if math.isfinite(raw_rho) else 0.0
    is_deterministic = perfect_mapping_rate >= 0.999
    if is_deterministic:
        warning = (
            "CRITICAL: 'rating' maps deterministically to 'feedback' (1-2 -> 0, 3-5 -> 1). "
            "Exclude 'rating' from model features to prevent target leakage."
        )
    else:
        warning = (
            "No deterministic rating-to-feedback mapping detected; verify feature independence before modeling."
        )
    return RatingLeakageAudit(
        crosstab=crosstab,
        perfect_mapping_rate=perfect_mapping_rate,
        spearman_rho=spearman_rho,
        is_deterministic_leakage=is_deterministic,
        leakage_warning=warning,
    )


def compute_variation_sentiment(
    df: pd.DataFrame,
    top_n: int = 12,
    min_count: int = 1,
) -> list[dict[str, Any]]:
    if top_n < 1:
        raise InvalidArgumentError(f"top_n must be >= 1, got {top_n}.")
    if min_count < 1:
        raise InvalidArgumentError(f"min_count must be >= 1, got {min_count}.")
    require_columns(df, ["variation", "feedback", "rating"])
    if df.empty:
        raise EmptyDataError("Cannot compute variation sentiment on empty DataFrame.")
    working = pd.DataFrame(
        {
            "variation": as_series(df, "variation").astype(str),
            "feedback": as_series(df, "feedback").astype(int),
            "rating": as_series(df, "rating").astype(float),
        }
    )
    records: list[dict[str, Any]] = []
    for variation_name, group in working.groupby("variation", sort=True):
        count = len(group)
        if count < min_count:
            continue
        fb = as_series(group, "feedback")
        pos_count = int((fb == 1).sum())
        neg_count = int((fb == 0).sum())
        records.append(
            {
                "variation": str(variation_name),
                "count": count,
                "positive_count": pos_count,
                "negative_count": neg_count,
                "positive_rate": pos_count / count,
                "negative_rate": neg_count / count,
                "mean_rating": float(as_series(group, "rating").mean()),
            }
        )
    records.sort(key=lambda item: (-int(item["count"]), str(item["variation"])))
    return records[:top_n]


def compute_top_words(df: pd.DataFrame, top_n: int = 15) -> dict[int, list[tuple[str, int]]]:
    if top_n < 1:
        raise InvalidArgumentError(f"top_n must be >= 1, got {top_n}.")
    require_columns(df, ["cleaned_text", "feedback"])
    if df.empty:
        raise EmptyDataError("Cannot compute top words on empty DataFrame.")
    feedback = as_series(df, "feedback")
    texts = as_series(df, "cleaned_text")
    result: dict[int, list[tuple[str, int]]] = {}
    for label in (0, 1):
        counter: Counter[str] = Counter()
        for text in texts.loc[feedback == label].tolist():
            tokens = str(text).split()
            counter.update(tokens)
        ranked = sorted(counter.items(), key=lambda pair: (-pair[1], pair[0]))
        result[label] = ranked[:top_n]
    return result


def run_data_analysis(
    df: pd.DataFrame,
    top_n_variations: int = 12,
    top_n_words: int = 15,
) -> DataAuditSummary:
    class_balance = compute_class_balance(df)
    overall_length, length_by_feedback, length_mwu_pvalue = compute_length_stats(df)
    rating_leakage = audit_rating_leakage(df)
    top_variations = compute_variation_sentiment(df, top_n=top_n_variations)
    top_words_by_class = compute_top_words(df, top_n=top_n_words)
    return DataAuditSummary(
        class_balance=class_balance,
        overall_length=overall_length,
        length_by_feedback=length_by_feedback,
        length_mwu_pvalue=length_mwu_pvalue,
        rating_leakage=rating_leakage,
        top_variations=top_variations,
        top_words_by_class=top_words_by_class,
    )
