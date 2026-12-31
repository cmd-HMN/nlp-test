from __future__ import annotations

from pathlib import Path

from src.common.io import write_markdown
from src.common.report import markdown_table
from src.model.comparison import BenchmarkResult


def build_model_fragment(
    result: BenchmarkResult,
    asset_prefix: str = "../assets",
) -> str:
    selected_eval = next(
        (ev for ev in result.evaluations if ev.name == result.selected_name),
        result.evaluations[0],
    )
    comparison_table = markdown_table(
        [
            "Model",
            "Selected",
            "CV Macro-F1",
            "CV Neg-F1",
            "CV ROC-AUC",
            "Test Acc",
            "Test Macro-F1",
            "Test Neg-F1",
            "Test ROC-AUC",
            "CV-Test Gap",
        ],
        [
            [
                ev.display_name,
                "Yes" if ev.selected else "",
                f"{ev.cv_macro_f1:.4f} +/- {ev.cv_macro_f1_std:.4f}",
                f"{ev.cv_neg_f1:.4f}",
                f"{ev.cv_roc_auc:.4f}",
                f"{ev.test_accuracy:.4f}",
                f"{ev.test_macro_f1:.4f}",
                f"{ev.test_neg_f1:.4f}",
                f"{ev.test_roc_auc:.4f}",
                f"{ev.cv_test_gap:+.4f} ({ev.cv_test_flag})",
            ]
            for ev in result.evaluations
        ],
        alignments=["left", "center", "right", "right", "right", "right", "right", "right", "right", "right"],
    )

    per_class_table = markdown_table(
        ["Class", "Precision", "Recall", "F1-Score"],
        [
            [
                "Positive (1)",
                f"{selected_eval.test_pos_precision:.4f}",
                f"{selected_eval.test_pos_recall:.4f}",
                f"{selected_eval.test_pos_f1:.4f}",
            ],
            [
                "Negative (0)",
                f"{selected_eval.test_neg_precision:.4f}",
                f"{selected_eval.test_neg_recall:.4f}",
                f"{selected_eval.test_neg_f1:.4f}",
            ],
        ],
        alignments=["left", "right", "right", "right"],
    )

    tn, fp = selected_eval.confusion_matrix[0]
    fn, tp = selected_eval.confusion_matrix[1]
    cm_summary = (
        f"- **True Negatives (TN)**: `{tn:,}` | **False Positives (FP)**: `{fp:,}`\n"
        f"- **False Negatives (FN)**: `{fn:,}` | **True Positives (TP)**: `{tp:,}`"
    )

    rationale = (
        "## Metric Priority & Literature Justification\n\n"
        "Because the cleaned Amazon Echo review corpus exhibits a **91.4% positive / 8.6% negative** class imbalance, "
        "raw accuracy suffers from the majority-class paradox: a classifier predicting mostly positive reviews easily "
        "exceeds 91% accuracy while missing almost all negative complaints (as demonstrated by Multinomial Naive Bayes). "
        "Model selection therefore prioritizes **5-fold CV Macro-F1** (tie-broken by **CV ROC-AUC**) to enforce balanced "
        "precision and recall on the minority negative class:\n\n"
        "- **Linear Discriminative Models on High-Dimensional Sparse Text** (*Pang et al., EMNLP 2002*): "
        "Regularized linear classifiers (Logistic Regression and Linear SVM) outperform generative Naive Bayes "
        "baselines on sentiment polarity when paired with rich lexical n-grams.\n"
        "- **Unigram + Bigram Linear Sentiment Classification** (*Wang & Manning, ACL 2012*): "
        "Class-balanced Logistic Regression over sublinear TF-IDF unigrams and bigrams captures negation polarity flips "
        "(`not work`, `not good`, `never buy`) while outputting well-calibrated probabilities.\n"
        "- **Skew-Corrected Naive Bayes** (*Rennie et al., ICML 2003*): "
        "Complement Naive Bayes explicitly corrects the class-frequency skew that collapses standard Multinomial Naive "
        "Bayes on imbalanced text corpora."
    )

    sections = [
        (
            "## 4-Classifier Sentiment Benchmark\n\n"
            f"**Selected Production Model**: `{result.selected_display_name}` (`{result.selected_name}`)\n\n"
            + comparison_table
        ),
        (
            f"## Selected Model Holdout Diagnostics ({result.selected_display_name})\n\n"
            + per_class_table
            + "\n\n"
            + cm_summary
        ),
        rationale,
        (
            "## Model Evaluation Charts\n\n"
            f"![All Confusion Matrices]({asset_prefix}/confusion_matrices.png)\n\n"
            f"![Selected Model Confusion Matrix]({asset_prefix}/selected_model_confusion_matrix.png)\n\n"
            f"![Model Comparison]({asset_prefix}/model_comparison.png)\n\n"
            f"![CV vs Test Comparison]({asset_prefix}/cv_vs_test_comparison.png)\n\n"
            f"![ROC Curves]({asset_prefix}/roc_curves.png)"
        ),
    ]
    return "\n\n".join(sections) + "\n"


def build_model_readme(result: BenchmarkResult) -> str:
    selected_eval = next(
        (ev for ev in result.evaluations if ev.name == result.selected_name),
        result.evaluations[0],
    )
    commands_table = markdown_table(
        ["Subcommand", "Purpose"],
        [
            ["`uv run python -m src.model run`", "Benchmark 4 classifiers, export `models/best_model.joblib`, render 5 PNGs, and write reports"],
            ["`uv run python -m src.model compare`", "Run 5-fold CV + holdout benchmark and export CSV/MD comparison tables + best model"],
            ["`uv run python -m src.model plot`", "Render all 5 model evaluation charts to `src/assets/`"],
            ["`uv run python -m src.model report`", "Regenerate `src/assets/fragments/model.md` and `src/model/README.md`"],
        ],
        alignments=["left", "left"],
    )
    header = (
        '<div align="center">\n\n'
        "# `src.model` — 4-Classifier Benchmark & Model Export\n\n"
        "[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](../../.python-version)\n"
        f"[![Selected Model](https://img.shields.io/badge/Selected-{result.selected_display_name.replace(' ', '_')}-0f766e)](../../models/best_model.joblib)\n"
        f"[![Test ROC-AUC](https://img.shields.io/badge/Holdout_ROC--AUC-{selected_eval.test_roc_auc:.4f}-1d4ed8)](#4-classifier-sentiment-benchmark)\n\n"
        "[Root](../../README.md) · [Data](../data/README.md) · [Preprocess](../preprocess/README.md) · "
        "**Model** · [Common](../common/README.md)\n\n"
        "</div>\n\n---\n\n"
        "## CLI Commands\n\n"
        + commands_table
        + "\n\n---\n\n"
    )
    body = build_model_fragment(result, asset_prefix="../assets")
    footer = "\n---\n\n## License\n\nLicensed under the [MIT License](../../LICENSE).\n"
    return header + body + footer


def write_model_reports(
    result: BenchmarkResult,
    *,
    fragment_path: str | Path = Path("src/assets/fragments/model.md"),
    readme_path: str | Path = Path("src/model/README.md"),
) -> tuple[Path, Path]:
    fragment_out = write_markdown(build_model_fragment(result), fragment_path)
    readme_out = write_markdown(build_model_readme(result), readme_path)
    return fragment_out, readme_out
