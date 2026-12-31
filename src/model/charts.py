from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
from src.model.comparison import BenchmarkResult, ModelEvaluation

_ROC_PALETTE: tuple[str, ...] = (POS_COLOR, ACCENT_COLOR, "#d97706", NEG_COLOR)


def _draw_cm_panel(ax: Any, evaluation: ModelEvaluation, *, detailed: bool = False) -> None:
    cm = np.array(evaluation.confusion_matrix, dtype=int)
    row_totals = cm.sum(axis=1, keepdims=True)
    safe_totals = np.where(row_totals == 0, 1, row_totals)
    pct = (cm / safe_totals) * 100.0

    ax.imshow(pct, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
    ax.grid(False)
    for row_idx in range(2):
        for col_idx in range(2):
            val = int(cm[row_idx, col_idx])
            share = float(pct[row_idx, col_idx])
            text_color = "white" if share >= 55.0 else "#0f172a"
            ax.text(
                col_idx,
                row_idx,
                f"{val:,}\n({share:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11 if detailed else 10,
                fontweight="bold",
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Neg (0)", "Pos (1)"])
    ax.set_yticklabels(["Neg (0)", "Pos (1)"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    badge = " [SELECTED]" if evaluation.selected else ""
    if detailed:
        title = (
            f"{evaluation.display_name}{badge}\n"
            f"Macro-F1={evaluation.test_macro_f1:.4f} | Neg-F1={evaluation.test_neg_f1:.4f} | "
            f"ROC-AUC={evaluation.test_roc_auc:.4f}"
        )
    else:
        title = f"{evaluation.display_name}{badge}\nMacro-F1={evaluation.test_macro_f1:.3f}"
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)


def plot_confusion_matrices(
    evaluations: Sequence[ModelEvaluation],
    output_path: str | Path,
) -> Path:
    configure_matplotlib()
    if not evaluations:
        raise EmptyDataError("Cannot plot confusion matrices: no evaluations provided.")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2))
    flat_axes = list(axes.flat)
    for idx, ax in enumerate(flat_axes):
        if idx < len(evaluations):
            _draw_cm_panel(ax, evaluations[idx], detailed=False)
        else:
            ax.axis("off")

    fig.suptitle(
        "Holdout Confusion Matrices Across All 4 Classifiers (Row-Normalized %)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_selected_confusion_matrix(
    evaluation: ModelEvaluation,
    output_path: str | Path,
) -> Path:
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    _draw_cm_panel(ax, evaluation, detailed=True)
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_model_comparison(
    evaluations: Sequence[ModelEvaluation],
    output_path: str | Path,
) -> Path:
    configure_matplotlib()
    if not evaluations:
        raise EmptyDataError("Cannot plot model comparison: no evaluations provided.")

    names = [ev.display_name for ev in evaluations]
    metric_specs = (
        ("Accuracy", [ev.test_accuracy for ev in evaluations], NEUTRAL_COLOR),
        ("Weighted-F1", [ev.test_weighted_f1 for ev in evaluations], "#0284c7"),
        ("Macro-F1", [ev.test_macro_f1 for ev in evaluations], POS_COLOR),
        ("Negative-F1", [ev.test_neg_f1 for ev in evaluations], NEG_COLOR),
        ("ROC-AUC", [ev.test_roc_auc for ev in evaluations], ACCENT_COLOR),
    )

    x = np.arange(len(names))
    width = 0.155
    offsets = np.linspace(-2.0 * width, 2.0 * width, len(metric_specs))

    fig, ax = plt.subplots(figsize=(13.0, 5.4))
    for offset, (label, values, color) in zip(offsets, metric_specs, strict=True):
        bars = ax.bar(x + offset, values, width, label=label, color=color, alpha=0.92)
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.012,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Holdout Test Score")
    ax.set_title("4-Classifier Holdout Sentiment Benchmark (Test Split)", fontsize=12.5, fontweight="bold")
    ax.legend(ncol=5, frameon=True, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_cv_vs_test_comparison(
    evaluations: Sequence[ModelEvaluation],
    output_path: str | Path,
) -> Path:
    configure_matplotlib()
    if not evaluations:
        raise EmptyDataError("Cannot plot CV vs Test comparison: no evaluations provided.")

    names = [ev.display_name for ev in evaluations]
    cv_scores = [ev.cv_macro_f1 for ev in evaluations]
    cv_stds = [ev.cv_macro_f1_std for ev in evaluations]
    test_scores = [ev.test_macro_f1 for ev in evaluations]

    x = np.arange(len(names))
    width = 0.34

    fig, ax = plt.subplots(figsize=(11.2, 5.0))
    bars_cv = ax.bar(
        x - width / 2.0,
        cv_scores,
        width,
        yerr=cv_stds,
        capsize=4,
        label="5-Fold CV Macro-F1 (+/- 1 std)",
        color=ACCENT_COLOR,
        alpha=0.9,
    )
    bars_test = ax.bar(
        x + width / 2.0,
        test_scores,
        width,
        label="Holdout Test Macro-F1",
        color=POS_COLOR,
        alpha=0.9,
    )

    for bar, err in zip(bars_cv, cv_stds, strict=True):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + err + 0.015,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    for bar in bars_test:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.015,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Macro-F1 Score")
    ax.set_title("Generalization Audit: 5-Fold Stratified CV vs Holdout Test Macro-F1", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, loc="lower right")
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_roc_curves(
    evaluations: Sequence[ModelEvaluation],
    output_path: str | Path,
) -> Path:
    configure_matplotlib()
    if not evaluations:
        raise EmptyDataError("Cannot plot ROC curves: no evaluations provided.")

    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    for idx, ev in enumerate(evaluations):
        color = _ROC_PALETTE[idx % len(_ROC_PALETTE)]
        linewidth = 2.6 if ev.selected else 1.8
        suffix = " [Selected]" if ev.selected else ""
        ax.plot(
            ev.fpr,
            ev.tpr,
            color=color,
            linewidth=linewidth,
            label=f"{ev.display_name}{suffix} (AUC = {ev.test_roc_auc:.4f})",
        )

    ax.plot([0.0, 1.0], [0.0, 1.0], color=NEUTRAL_COLOR, linestyle="--", linewidth=1.2, label="Chance (AUC = 0.5000)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Holdout ROC Curves Across All 4 Sentiment Classifiers", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    return save_figure(fig, output_path)


def generate_all_model_charts(
    result: BenchmarkResult,
    assets_dir: str | Path,
) -> dict[str, Path]:
    out_dir = Path(assets_dir)
    selected_eval = next(
        (ev for ev in result.evaluations if ev.name == result.selected_name),
        result.evaluations[0],
    )
    return {
        "confusion_matrices": plot_confusion_matrices(
            result.evaluations,
            out_dir / "confusion_matrices.png",
        ),
        "selected_model_confusion_matrix": plot_selected_confusion_matrix(
            selected_eval,
            out_dir / "selected_model_confusion_matrix.png",
        ),
        "model_comparison": plot_model_comparison(
            result.evaluations,
            out_dir / "model_comparison.png",
        ),
        "cv_vs_test_comparison": plot_cv_vs_test_comparison(
            result.evaluations,
            out_dir / "cv_vs_test_comparison.png",
        ),
        "roc_curves": plot_roc_curves(
            result.evaluations,
            out_dir / "roc_curves.png",
        ),
    }
