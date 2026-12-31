from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wordcloud import WordCloud

from src.common.errors import AnalysisError
from src.common.plotting import (
    ACCENT_COLOR,
    NEG_COLOR,
    NEUTRAL_COLOR,
    POS_COLOR,
    configure_matplotlib,
    save_figure,
)
from src.common.validation import as_series, require_columns
from src.data.analysis import ClassBalanceSummary, DataAuditSummary


def plot_sentiment_wordclouds(df: pd.DataFrame, output_path: str | Path) -> Path:
    configure_matplotlib()
    require_columns(df, ["cleaned_text", "feedback"])
    feedback = as_series(df, "feedback")
    texts = as_series(df, "cleaned_text").astype(str)

    pos_series = texts.loc[feedback == 1]
    neg_series = texts.loc[feedback == 0]
    pos_corpus = " ".join(tok for tok in pos_series.tolist() if tok.strip())
    neg_corpus = " ".join(tok for tok in neg_series.tolist() if tok.strip())
    if not pos_corpus and not neg_corpus:
        raise AnalysisError("Cannot generate word clouds: both sentiment classes have zero tokens.")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    panels = (
        (axes[0], pos_corpus, len(pos_series), "Positive Reviews", "YlGn"),
        (axes[1], neg_corpus, len(neg_series), "Negative Reviews", "Reds"),
    )
    for ax, corpus, count, title, cmap in panels:
        if corpus:
            cloud = WordCloud(
                width=800,
                height=450,
                background_color="white",
                max_words=120,
                random_state=42,
                collocations=False,
                colormap=cmap,
            ).generate(corpus)
            ax.imshow(cloud, interpolation="bilinear")
        else:
            ax.text(
                0.5,
                0.5,
                "No tokens available",
                ha="center",
                va="center",
                fontsize=12,
                color=NEUTRAL_COLOR,
                transform=ax.transAxes,
            )
        ax.axis("off")
        ax.set_title(f"{title} (n={count:,})", fontsize=12, fontweight="bold", pad=10)

    fig.suptitle(
        "RevNLP Sentiment Word Clouds (Negation-Aware Cleaned Corpus)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_class_distribution(
    df: pd.DataFrame,
    summary: ClassBalanceSummary,
    output_path: str | Path,
) -> Path:
    configure_matplotlib()
    require_columns(df, ["rating", "feedback"])
    rating = as_series(df, "rating").astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    labels = ["Positive (1)", "Negative (0)"]
    counts = [summary.positive_count, summary.negative_count]
    rates = [summary.positive_rate * 100.0, summary.negative_rate * 100.0]
    bars_left = axes[0].bar(labels, counts, color=[POS_COLOR, NEG_COLOR], width=0.55)
    axes[0].set_title("Feedback Class Distribution", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Review Count")
    max_left = max(counts) if counts else 1
    axes[0].set_ylim(0, max_left * 1.18)
    for bar, count, rate in zip(bars_left, counts, rates, strict=True):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_left * 0.02,
            f"{count:,}\n({rate:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    stars = [1, 2, 3, 4, 5]
    star_counts = [int((rating == s).sum()) for s in stars]
    star_colors = [NEG_COLOR if s <= 2 else POS_COLOR for s in stars]
    bars_right = axes[1].bar([str(s) for s in stars], star_counts, color=star_colors, width=0.6)
    axes[1].set_title("Star Rating Distribution (Colored by Feedback)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Star Rating")
    axes[1].set_ylabel("Review Count")
    max_right = max(star_counts) if star_counts else 1
    axes[1].set_ylim(0, max_right * 1.18)
    for bar, count in zip(bars_right, star_counts, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_right * 0.02,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_review_length_distribution(
    df: pd.DataFrame,
    summary: DataAuditSummary,
    output_path: str | Path,
    max_words_clip: int = 80,
) -> Path:
    configure_matplotlib()
    require_columns(df, ["word_count", "feedback"])
    words = as_series(df, "word_count").astype(float).clip(lower=0, upper=max_words_clip)
    feedback = as_series(df, "feedback")

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    bins = np.linspace(0, max_words_clip, 26).tolist()

    pos_words = words.loc[feedback == 1].to_numpy(dtype=float)
    neg_words = words.loc[feedback == 0].to_numpy(dtype=float)

    if len(pos_words) > 0:
        ax.hist(
            pos_words,
            bins=bins,
            density=True,
            alpha=0.45,
            color=POS_COLOR,
            label=f"Positive (n={len(pos_words):,})",
        )
    if len(neg_words) > 0:
        ax.hist(
            neg_words,
            bins=bins,
            density=True,
            alpha=0.45,
            color=NEG_COLOR,
            label=f"Negative (n={len(neg_words):,})",
        )

    if 1 in summary.length_by_feedback:
        pos_med = min(summary.length_by_feedback[1].median_words, float(max_words_clip))
        ax.axvline(pos_med, color=POS_COLOR, linestyle="--", linewidth=1.8, label=f"Pos Median ({pos_med:.1f})")
    if 0 in summary.length_by_feedback:
        neg_med = min(summary.length_by_feedback[0].median_words, float(max_words_clip))
        ax.axvline(neg_med, color=NEG_COLOR, linestyle="--", linewidth=1.8, label=f"Neg Median ({neg_med:.1f})")

    if summary.length_mwu_pvalue is not None:
        p_text = (
            "Mann-Whitney U: p < 1e-4"
            if summary.length_mwu_pvalue < 1e-4
            else f"Mann-Whitney U: p = {summary.length_mwu_pvalue:.4f}"
        )
        ax.text(
            0.98,
            0.88,
            p_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": ACCENT_COLOR},
        )

    ax.set_title(f"Cleaned Review Word-Count Distribution (Clipped at {max_words_clip} Words)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Cleaned Word Count")
    ax.set_ylabel("Density")
    ax.legend(frameon=True, loc="upper right", bbox_to_anchor=(0.98, 0.78))
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_variation_sentiment_rates(variation_df: pd.DataFrame, output_path: str | Path) -> Path:
    configure_matplotlib()
    require_columns(variation_df, ["variation", "count", "positive_rate", "negative_rate"])
    if variation_df.empty:
        raise AnalysisError("Cannot plot variation sentiment rates on empty DataFrame.")

    ordered = variation_df.iloc[::-1].reset_index(drop=True)
    names = as_series(ordered, "variation").astype(str).tolist()
    counts = as_series(ordered, "count").astype(int).tolist()
    pos_pct = (as_series(ordered, "positive_rate").astype(float) * 100.0).to_numpy()
    neg_pct = (as_series(ordered, "negative_rate").astype(float) * 100.0).to_numpy()

    fig, ax = plt.subplots(figsize=(11, max(4.5, len(names) * 0.45)))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, pos_pct, color=POS_COLOR, label="Positive %")
    ax.barh(y_pos, neg_pct, left=pos_pct, color=NEG_COLOR, label="Negative %")

    for idx, count in enumerate(counts):
        ax.text(101.5, idx, f"n={count:,}", va="center", ha="left", fontsize=9, color=NEUTRAL_COLOR)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 114)
    ax.set_xlabel("Share of Reviews (%)")
    ax.set_title("Sentiment Breakdown Across Top Product Variations", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    return save_figure(fig, output_path)


def generate_all_data_plots(
    df: pd.DataFrame,
    summary: DataAuditSummary,
    assets_dir: str | Path,
) -> dict[str, Path]:
    out_dir = Path(assets_dir)
    variation_df = pd.DataFrame(summary.top_variations)
    return {
        "sentiment_wordclouds": plot_sentiment_wordclouds(df, out_dir / "sentiment_wordclouds.png"),
        "class_distribution": plot_class_distribution(
            df,
            summary.class_balance,
            out_dir / "class_distribution.png",
        ),
        "review_length_distribution": plot_review_length_distribution(
            df,
            summary,
            out_dir / "review_length_distribution.png",
        ),
        "variation_sentiment_rates": plot_variation_sentiment_rates(
            variation_df,
            out_dir / "variation_sentiment_rates.png",
        ),
    }
