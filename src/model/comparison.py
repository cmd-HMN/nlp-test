from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.common.errors import (
    AnalysisError,
    EmptyDataError,
    InvalidArgumentError,
    MalformedDataError,
)
from src.common.io import load_artifact, save_artifact, write_csv, write_markdown
from src.common.report import markdown_table
from src.common.validation import as_series, require_columns
from src.model.classifiers import DISPLAY_NAMES, MODEL_NAMES, build_classifiers

DEFAULT_TRAIN_PATH: Path = Path("data/splits/train.csv")
DEFAULT_TEST_PATH: Path = Path("data/splits/test.csv")
DEFAULT_VECTORIZER_PATH: Path = Path("models/tfidf_vectorizer.joblib")
DEFAULT_BEST_MODEL_PATH: Path = Path("models/best_model.joblib")
DEFAULT_COMPARISON_CSV: Path = Path("src/assets/model_comparison.csv")
DEFAULT_COMPARISON_MD: Path = Path("src/assets/model_comparison.md")


@dataclass(frozen=True)
class ModelEvaluation:
    name: str
    display_name: str
    cv_accuracy: float
    cv_accuracy_std: float
    cv_macro_f1: float
    cv_macro_f1_std: float
    cv_neg_f1: float
    cv_roc_auc: float
    train_macro_f1: float
    test_accuracy: float
    test_macro_f1: float
    test_weighted_f1: float
    test_pos_precision: float
    test_pos_recall: float
    test_pos_f1: float
    test_neg_precision: float
    test_neg_recall: float
    test_neg_f1: float
    test_roc_auc: float
    cv_test_gap: float
    train_cv_gap: float
    cv_test_flag: str
    overfit_flag: str
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    fpr: tuple[float, ...]
    tpr: tuple[float, ...]
    selected: bool = False

    def to_metric_row(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "selected": self.selected,
            "cv_accuracy": self.cv_accuracy,
            "cv_accuracy_std": self.cv_accuracy_std,
            "cv_macro_f1": self.cv_macro_f1,
            "cv_macro_f1_std": self.cv_macro_f1_std,
            "cv_neg_f1": self.cv_neg_f1,
            "cv_roc_auc": self.cv_roc_auc,
            "train_macro_f1": self.train_macro_f1,
            "test_accuracy": self.test_accuracy,
            "test_macro_f1": self.test_macro_f1,
            "test_weighted_f1": self.test_weighted_f1,
            "test_pos_precision": self.test_pos_precision,
            "test_pos_recall": self.test_pos_recall,
            "test_pos_f1": self.test_pos_f1,
            "test_neg_precision": self.test_neg_precision,
            "test_neg_recall": self.test_neg_recall,
            "test_neg_f1": self.test_neg_f1,
            "test_roc_auc": self.test_roc_auc,
            "cv_test_gap": self.cv_test_gap,
            "train_cv_gap": self.train_cv_gap,
            "cv_test_flag": self.cv_test_flag,
            "overfit_flag": self.overfit_flag,
        }


@dataclass(frozen=True)
class BenchmarkResult:
    evaluations: tuple[ModelEvaluation, ...]
    selected_name: str
    selected_display_name: str
    best_estimator: BaseEstimator
    comparison_df: pd.DataFrame


def load_saved_vectorizer(path: str | Path = DEFAULT_VECTORIZER_PATH) -> TfidfVectorizer:
    artifact = load_artifact(path)
    if not isinstance(artifact, TfidfVectorizer):
        raise MalformedDataError(f"Expected TfidfVectorizer artifact, got {type(artifact).__name__}.")
    if not hasattr(artifact, "vocabulary_"):
        raise MalformedDataError("Loaded TfidfVectorizer is not fitted.")
    return artifact


def _extract_texts(df: pd.DataFrame, text_col: str) -> list[str]:
    values = as_series(df, text_col).tolist()
    return ["" if item is None or (isinstance(item, float) and np.isnan(item)) else str(item) for item in values]


def _predict_positive_proba(estimator: Any, x_matrix: Any) -> np.ndarray:
    probs = np.asarray(estimator.predict_proba(x_matrix), dtype=float)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise AnalysisError(f"Classifier {type(estimator).__name__} returned invalid probability shape.")
    classes = list(getattr(estimator, "classes_", [0, 1]))
    pos_index = classes.index(1) if 1 in classes else 1
    return probs[:, pos_index]


def evaluate_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    *,
    text_col: str = "cleaned_text",
    target_col: str = "feedback",
    cv_folds: int = 5,
    random_state: int = 42,
    svc_calibration_cv: int = 5,
) -> BenchmarkResult:
    if train_df.empty:
        raise EmptyDataError("Training DataFrame is empty.")
    if test_df.empty:
        raise EmptyDataError("Test DataFrame is empty.")
    if cv_folds < 2:
        raise InvalidArgumentError(f"cv_folds must be >= 2, got {cv_folds}.")
    if not hasattr(vectorizer, "vocabulary_"):
        raise MalformedDataError("Provided TfidfVectorizer must be fitted before model evaluation.")

    require_columns(train_df, [text_col, target_col])
    require_columns(test_df, [text_col, target_col])

    train_texts = _extract_texts(train_df, text_col)
    test_texts = _extract_texts(test_df, text_col)
    y_train = as_series(train_df, target_col).astype(int).to_numpy()
    y_test = as_series(test_df, target_col).astype(int).to_numpy()

    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        raise AnalysisError("Both train and test splits must contain both classes (0 and 1).")

    x_train = vectorizer.transform(train_texts)
    x_test = vectorizer.transform(test_texts)

    classifiers = build_classifiers(
        random_state=random_state,
        svc_calibration_cv=svc_calibration_cv,
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "neg_f1": make_scorer(f1_score, pos_label=0, zero_division=0),
        "roc_auc": "roc_auc",
    }

    raw_evaluations: list[ModelEvaluation] = []
    fitted_estimators: dict[str, BaseEstimator] = {}

    for name in MODEL_NAMES:
        template = classifiers[name]
        cv_pipeline = Pipeline(
            [
                ("tfidf", clone(vectorizer)),
                ("clf", clone(template)),
            ]
        )
        cv_scores = cross_validate(cv_pipeline, train_texts, y_train, cv=cv, scoring=scoring)

        estimator = cast(Any, clone(template))
        estimator.fit(x_train, y_train)
        fitted_estimators[name] = cast(BaseEstimator, estimator)

        y_train_pred = np.asarray(estimator.predict(x_train), dtype=int)
        y_test_pred = np.asarray(estimator.predict(x_test), dtype=int)
        y_test_prob = _predict_positive_proba(estimator, x_test)

        zero_div = cast(Any, 0)
        cv_macro_f1 = float(np.mean(cv_scores["test_macro_f1"]))
        train_macro_f1 = float(f1_score(y_train, y_train_pred, average="macro", zero_division=zero_div))
        test_macro_f1 = float(f1_score(y_test, y_test_pred, average="macro", zero_division=zero_div))

        cv_test_gap = cv_macro_f1 - test_macro_f1
        train_cv_gap = train_macro_f1 - cv_macro_f1
        cv_test_flag = "ok" if abs(cv_test_gap) <= 0.05 else "warn"
        overfit_flag = "ok" if train_cv_gap <= 0.10 else "overfit"

        cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
        cm_tuple: tuple[tuple[int, int], tuple[int, int]] = (
            (int(cm[0, 0]), int(cm[0, 1])),
            (int(cm[1, 0]), int(cm[1, 1])),
        )
        fpr_arr, tpr_arr, _ = roc_curve(y_test, y_test_prob)

        raw_evaluations.append(
            ModelEvaluation(
                name=name,
                display_name=DISPLAY_NAMES[name],
                cv_accuracy=float(np.mean(cv_scores["test_accuracy"])),
                cv_accuracy_std=float(np.std(cv_scores["test_accuracy"])),
                cv_macro_f1=cv_macro_f1,
                cv_macro_f1_std=float(np.std(cv_scores["test_macro_f1"])),
                cv_neg_f1=float(np.mean(cv_scores["test_neg_f1"])),
                cv_roc_auc=float(np.mean(cv_scores["test_roc_auc"])),
                train_macro_f1=train_macro_f1,
                test_accuracy=float(accuracy_score(y_test, y_test_pred)),
                test_macro_f1=test_macro_f1,
                test_weighted_f1=float(f1_score(y_test, y_test_pred, average="weighted", zero_division=zero_div)),
                test_pos_precision=float(precision_score(y_test, y_test_pred, pos_label=1, zero_division=zero_div)),
                test_pos_recall=float(recall_score(y_test, y_test_pred, pos_label=1, zero_division=zero_div)),
                test_pos_f1=float(f1_score(y_test, y_test_pred, pos_label=1, zero_division=zero_div)),
                test_neg_precision=float(precision_score(y_test, y_test_pred, pos_label=0, zero_division=zero_div)),
                test_neg_recall=float(recall_score(y_test, y_test_pred, pos_label=0, zero_division=zero_div)),
                test_neg_f1=float(f1_score(y_test, y_test_pred, pos_label=0, zero_division=zero_div)),
                test_roc_auc=float(cast(Any, roc_auc_score(y_test, y_test_prob))),
                cv_test_gap=cv_test_gap,
                train_cv_gap=train_cv_gap,
                cv_test_flag=cv_test_flag,
                overfit_flag=overfit_flag,
                confusion_matrix=cm_tuple,
                fpr=tuple(float(v) for v in fpr_arr.tolist()),
                tpr=tuple(float(v) for v in tpr_arr.tolist()),
                selected=False,
            )
        )

    best_eval = max(raw_evaluations, key=lambda item: (item.cv_macro_f1, item.cv_roc_auc))
    final_evaluations = tuple(
        replace(item, selected=(item.name == best_eval.name)) for item in raw_evaluations
    )
    comparison_df = pd.DataFrame([item.to_metric_row() for item in final_evaluations])

    return BenchmarkResult(
        evaluations=final_evaluations,
        selected_name=best_eval.name,
        selected_display_name=best_eval.display_name,
        best_estimator=fitted_estimators[best_eval.name],
        comparison_df=comparison_df,
    )


def save_best_model(
    estimator: BaseEstimator,
    path: str | Path = DEFAULT_BEST_MODEL_PATH,
) -> Path:
    return save_artifact(estimator, path)


def load_best_model(path: str | Path = DEFAULT_BEST_MODEL_PATH) -> Any:
    return load_artifact(path)


def export_comparison_artifacts(
    result: BenchmarkResult,
    *,
    csv_path: str | Path = DEFAULT_COMPARISON_CSV,
    md_path: str | Path = DEFAULT_COMPARISON_MD,
) -> tuple[Path, Path]:
    written_csv = write_csv(result.comparison_df, csv_path)
    headers = [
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
        "Train-CV Gap",
    ]
    rows = [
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
            f"{ev.train_cv_gap:+.4f} ({ev.overfit_flag})",
        ]
        for ev in result.evaluations
    ]
    md_content = (
        "# RevNLP 4-Classifier Sentiment Benchmark\n\n"
        f"**Selected Production Model**: `{result.selected_display_name}` (`{result.selected_name}`)\n\n"
        + markdown_table(
            headers,
            rows,
            alignments=["left", "center", "right", "right", "right", "right", "right", "right", "right", "right", "right"],
        )
        + "\n"
    )
    written_md = write_markdown(md_content, md_path)
    return written_csv, written_md
