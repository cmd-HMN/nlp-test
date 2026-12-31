from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.common.errors import EmptyDataError
from src.common.plotting import (
    ACCENT_COLOR,
    NEG_COLOR,
    NEUTRAL_COLOR,
    POS_COLOR,
    configure_matplotlib,
    save_figure,
)
from src.preprocess.vectorizer import AblationRow


def plot_top_tfidf_ngrams(
    top_ngrams: Mapping[int, Sequence[tuple[str, float]]],
    output_path: str | Path,
) -> Path:
    configure_matplotlib()
    pos_items = list(top_ngrams.get(1, ()))
    neg_items = list(top_ngrams.get(0, ()))
    if not pos_items and not neg_items:
        raise EmptyDataError("Cannot plot top TF-IDF n-grams: both sentiment classes are empty.")

    max_rows = max(len(pos_items), len(neg_items), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, max(4.8, max_rows * 0.36)))
    panels = (
        (axes[0], pos_items, "Top Positive TF-IDF N-Grams", POS_COLOR),
        (axes[1], neg_items, "Top Negative TF-IDF N-Grams", NEG_COLOR),
    )

    for ax, items, title, color in panels:
        if not items:
            ax.text(
                0.5,
                0.5,
                "No n-grams available",
                ha="center",
                va="center",
                fontsize=11,
                color=NEUTRAL_COLOR,
                transform=ax.transAxes,
            )
            ax.axis("off")
            ax.set_title(title, fontsize=12, fontweight="bold")
            continue

        ordered = list(reversed(items))
        terms = [term for term, _ in ordered]
        weights = [float(score) for _, score in ordered]
        y_pos = np.arange(len(terms))
        bars = ax.barh(y_pos, weights, color=color, alpha=0.88)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(terms, fontsize=9.5)
        ax.set_xlabel("Mean TF-IDF Class Contrast")
        ax.set_title(title, fontsize=12, fontweight="bold")
        max_w = max(abs(w) for w in weights) if weights else 1.0
        ax.set_xlim(0, max_w * 1.22 if max_w > 0 else 1.0)
        for bar, weight in zip(bars, weights, strict=True):
            ax.text(
                max(weight, 0.0) + max_w * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{weight:.4f}",
                va="center",
                ha="left",
                fontsize=8.5,
                color=NEUTRAL_COLOR,
            )

    fig.suptitle(
        "Class-Discriminative Sublinear TF-IDF N-Grams (Train Split Only)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_vectorizer_ablation(
    ablation_rows: Sequence[AblationRow],
    output_path: str | Path,
) -> Path:
    configure_matplotlib()
    if not ablation_rows:
        raise EmptyDataError("Cannot plot vectorizer ablation: no ablation rows provided.")

    names = [row.name for row in ablation_rows]
    macro_f1 = [row.cv_macro_f1 for row in ablation_rows]
    neg_f1 = [row.cv_neg_f1 for row in ablation_rows]
    roc_auc = [row.cv_roc_auc for row in ablation_rows]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    bars_macro = ax.bar(x - width, macro_f1, width, label="CV Macro-F1", color=POS_COLOR)
    bars_neg = ax.bar(x, neg_f1, width, label="CV Negative-F1", color=NEG_COLOR)
    bars_auc = ax.bar(x + width, roc_auc, width, label="CV ROC-AUC", color=ACCENT_COLOR)

    for bars in (bars_macro, bars_neg, bars_auc):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.012,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Cross-Validation Score")
    ax.set_title("Leak-Free Vectorizer Ablation (Stratified CV, Balanced Logistic Regression)", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, loc="lower right")
    fig.tight_layout()
    return save_figure(fig, output_path)


def generate_all_preprocess_charts(
    top_ngrams: Mapping[int, Sequence[tuple[str, float]]],
    ablation_rows: Sequence[AblationRow],
    assets_dir: str | Path,
) -> dict[str, Path]:
    out_dir = Path(assets_dir)
    return {
        "top_tfidf_ngrams": plot_top_tfidf_ngrams(top_ngrams, out_dir / "top_tfidf_ngrams.png"),
        "vectorizer_ablation": plot_vectorizer_ablation(ablation_rows, out_dir / "vectorizer_ablation.png"),
    }
