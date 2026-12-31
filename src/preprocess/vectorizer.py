from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.common.errors import (
    EmptyDataError,
    InvalidArgumentError,
    MalformedDataError,
    TransformError,
)
from src.common.io import load_artifact, save_artifact

DEFAULT_VECTORIZER_PATH: Path = Path("models/tfidf_vectorizer.joblib")


@dataclass(frozen=True)
class VectorizerConfig:
    ngram_range: tuple[int, int] = (1, 2)
    sublinear_tf: bool = True
    min_df: int | float = 2
    max_df: float = 0.95
    max_features: int | None = 5000
    norm: Literal["l1", "l2"] | None = "l2"
    token_pattern: str = r"(?u)\b[a-z]{2,}\b"


@dataclass(frozen=True)
class AblationRow:
    name: str
    ngram_range: tuple[int, int]
    sublinear_tf: bool
    use_idf: bool
    vocab_size: int
    nnz_train: int
    density_train: float
    cv_macro_f1: float
    cv_neg_f1: float
    cv_roc_auc: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ngram_range"] = list(self.ngram_range)
        return payload


def validate_vectorizer_config(config: VectorizerConfig) -> VectorizerConfig:
    ngram_min, ngram_max = config.ngram_range
    if ngram_min < 1 or ngram_max < ngram_min:
        raise InvalidArgumentError(f"Invalid ngram_range: {config.ngram_range}.")
    if isinstance(config.min_df, int) and not isinstance(config.min_df, bool):
        if config.min_df < 1:
            raise InvalidArgumentError(f"min_df integer must be >= 1, got {config.min_df}.")
    elif isinstance(config.min_df, float):
        if not (0.0 < config.min_df <= 1.0):
            raise InvalidArgumentError(f"min_df float must be in (0, 1], got {config.min_df}.")
    else:
        raise InvalidArgumentError(f"Invalid min_df value: {config.min_df!r}.")
    if not (0.0 < config.max_df <= 1.0):
        raise InvalidArgumentError(f"max_df must be in (0, 1], got {config.max_df}.")
    if isinstance(config.min_df, float) and config.min_df > config.max_df:
        raise InvalidArgumentError(f"min_df ({config.min_df}) cannot exceed max_df ({config.max_df}).")
    if config.max_features is not None and config.max_features < 1:
        raise InvalidArgumentError(f"max_features must be >= 1 or None, got {config.max_features}.")
    if config.norm not in (None, "l1", "l2"):
        raise InvalidArgumentError(f"norm must be 'l1', 'l2', or None, got {config.norm!r}.")
    return config


def build_tfidf_vectorizer(config: VectorizerConfig | None = None) -> TfidfVectorizer:
    cfg = validate_vectorizer_config(config or VectorizerConfig())
    params: dict[str, Any] = {
        "ngram_range": cfg.ngram_range,
        "sublinear_tf": cfg.sublinear_tf,
        "min_df": cfg.min_df,
        "max_df": cfg.max_df,
        "max_features": cfg.max_features,
        "norm": cfg.norm,
        "token_pattern": cfg.token_pattern,
    }
    return TfidfVectorizer(**params)


def _matrix_shape(matrix: csr_matrix) -> tuple[int, int]:
    shape = matrix.shape
    if shape is None or len(shape) != 2:
        raise TransformError("Sparse matrix does not have a valid 2D shape.")
    return int(shape[0]), int(shape[1])


def _to_text_list(texts: Sequence[Any] | pd.Series) -> list[str]:
    raw_items = texts.tolist() if isinstance(texts, pd.Series) else list(texts)
    return ["" if item is None or (isinstance(item, float) and np.isnan(item)) else str(item) for item in raw_items]


def fit_transform_train_test(
    train_texts: Sequence[Any] | pd.Series,
    test_texts: Sequence[Any] | pd.Series,
    *,
    config: VectorizerConfig | None = None,
) -> tuple[TfidfVectorizer, csr_matrix, csr_matrix]:
    train_list = _to_text_list(train_texts)
    test_list = _to_text_list(test_texts)
    if not train_list:
        raise EmptyDataError("train_texts cannot be empty.")
    if not test_list:
        raise EmptyDataError("test_texts cannot be empty.")

    vectorizer = build_tfidf_vectorizer(config)
    try:
        x_train = csr_matrix(vectorizer.fit_transform(train_list))
    except ValueError as exc:
        raise TransformError(f"TF-IDF fitting failed: {exc}") from exc
    _, n_features = _matrix_shape(x_train)
    if n_features == 0:
        raise TransformError("Fitted TF-IDF vocabulary is empty.")
    x_test = csr_matrix(vectorizer.transform(test_list))
    return vectorizer, x_train, x_test


def save_vectorizer(
    vectorizer: TfidfVectorizer,
    path: str | Path = DEFAULT_VECTORIZER_PATH,
) -> Path:
    if not hasattr(vectorizer, "vocabulary_"):
        raise TransformError("Cannot save an unfitted TfidfVectorizer.")
    return save_artifact(vectorizer, path)


def load_vectorizer(path: str | Path = DEFAULT_VECTORIZER_PATH) -> TfidfVectorizer:
    artifact = load_artifact(path)
    if not isinstance(artifact, TfidfVectorizer):
        raise MalformedDataError(f"Expected TfidfVectorizer artifact, got {type(artifact).__name__}.")
    if not hasattr(artifact, "vocabulary_"):
        raise MalformedDataError("Loaded TfidfVectorizer is not fitted.")
    return artifact


def extract_top_tfidf_ngrams(
    vectorizer: TfidfVectorizer,
    x_train: csr_matrix,
    y_train: Sequence[int] | pd.Series | np.ndarray,
    *,
    top_k: int = 15,
) -> dict[int, list[tuple[str, float]]]:
    if top_k < 1:
        raise InvalidArgumentError(f"top_k must be >= 1, got {top_k}.")
    if not hasattr(vectorizer, "vocabulary_"):
        raise TransformError("Vectorizer must be fitted before extracting n-grams.")
    y_arr = np.asarray(y_train, dtype=int)
    n_rows, _ = _matrix_shape(x_train)
    if len(y_arr) != n_rows:
        raise InvalidArgumentError("y_train length must match x_train row count.")

    feature_names = vectorizer.get_feature_names_out()
    pos_mask = y_arr == 1
    neg_mask = y_arr == 0
    if not np.any(pos_mask) or not np.any(neg_mask):
        raise TransformError("Both positive (1) and negative (0) classes are required.")

    pos_mean = np.asarray(x_train[pos_mask].mean(axis=0)).ravel()
    neg_mean = np.asarray(x_train[neg_mask].mean(axis=0)).ravel()
    pos_scores = pos_mean - neg_mean
    neg_scores = neg_mean - pos_mean

    pos_ranked = sorted(
        ((str(feature_names[i]), float(pos_scores[i])) for i in range(len(feature_names))),
        key=lambda pair: (-pair[1], pair[0]),
    )[:top_k]
    neg_ranked = sorted(
        ((str(feature_names[i]), float(neg_scores[i])) for i in range(len(feature_names))),
        key=lambda pair: (-pair[1], pair[0]),
    )[:top_k]
    return {0: neg_ranked, 1: pos_ranked}


def run_vectorizer_ablation(
    train_texts: Sequence[Any] | pd.Series,
    y_train: Sequence[int] | pd.Series | np.ndarray,
    *,
    cv_folds: int = 5,
    random_state: int = 42,
) -> list[AblationRow]:
    if cv_folds < 2:
        raise InvalidArgumentError(f"cv_folds must be >= 2, got {cv_folds}.")
    texts_list = _to_text_list(train_texts)
    y_arr = np.asarray(y_train, dtype=int)
    if not texts_list:
        raise EmptyDataError("train_texts cannot be empty for ablation.")
    if len(texts_list) != len(y_arr):
        raise InvalidArgumentError("train_texts and y_train must have matching lengths.")

    token_pattern = r"(?u)\b[a-z]{2,}\b"
    specs: tuple[tuple[str, CountVectorizer | TfidfVectorizer, tuple[int, int], bool, bool], ...] = (
        (
            "CountVectorizer (1,1)",
            CountVectorizer(
                ngram_range=(1, 1),
                min_df=2,
                max_df=0.95,
                max_features=5000,
                token_pattern=token_pattern,
            ),
            (1, 1),
            False,
            False,
        ),
        (
            "TF-IDF (1,1)",
            TfidfVectorizer(
                ngram_range=(1, 1),
                sublinear_tf=False,
                min_df=2,
                max_df=0.95,
                max_features=5000,
                token_pattern=token_pattern,
            ),
            (1, 1),
            False,
            True,
        ),
        (
            "TF-IDF (1,2)",
            TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=False,
                min_df=2,
                max_df=0.95,
                max_features=5000,
                token_pattern=token_pattern,
            ),
            (1, 2),
            False,
            True,
        ),
        (
            "Sublinear TF-IDF (1,2)",
            TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=2,
                max_df=0.95,
                max_features=5000,
                token_pattern=token_pattern,
            ),
            (1, 2),
            True,
            True,
        ),
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "macro_f1": "f1_macro",
        "neg_f1": make_scorer(f1_score, pos_label=0, zero_division=0),
        "roc_auc": "roc_auc",
    }

    rows: list[AblationRow] = []
    for name, template_vec, ngram_range, sublinear_tf, use_idf in specs:
        fitted_vec = cast(CountVectorizer | TfidfVectorizer, clone(template_vec))
        matrix = csr_matrix(fitted_vec.fit_transform(texts_list))
        n_rows, vocab_size = _matrix_shape(matrix)
        nnz_train = int(matrix.nnz)
        density_train = nnz_train / float(n_rows * vocab_size) if vocab_size > 0 else 0.0

        pipeline = Pipeline(
            [
                ("vec", clone(template_vec)),
                (
                    "clf",
                    LogisticRegression(
                        alpha=0.5,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        scores = cross_validate(pipeline, texts_list, y_arr, cv=cv, scoring=scoring)
        rows.append(
            AblationRow(
                name=name,
                ngram_range=ngram_range,
                sublinear_tf=sublinear_tf,
                use_idf=use_idf,
                vocab_size=vocab_size,
                nnz_train=nnz_train,
                density_train=density_train,
                cv_macro_f1=float(np.mean(scores["test_macro_f1"])),
                cv_neg_f1=float(np.mean(scores["test_neg_f1"])),
                cv_roc_auc=float(np.mean(scores["test_roc_auc"])),
            )
        )
    return rows
