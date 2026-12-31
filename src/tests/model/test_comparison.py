from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from src.common.errors import (
    EmptyDataError,
    InputNotFoundError,
    InvalidArgumentError,
    MalformedDataError,
    MissingColumnError,
)
from src.common.io import save_artifact
from src.model import (
    MODEL_NAMES,
    build_classifiers,
    evaluate_models,
    export_comparison_artifacts,
    load_best_model,
    load_saved_vectorizer,
    save_best_model,
)


def _synthetic_splits() -> tuple[pd.DataFrame, pd.DataFrame, TfidfVectorizer]:
    pos_phrases = [
        "great speaker love sound quality",
        "amazing sound speaker works great",
        "love smart speaker easy setup",
        "great product love sound",
        "easy setup works great speaker",
        "amazing speaker love quality",
        "great sound easy setup works",
        "love speaker great quality",
        "works great amazing sound",
        "easy setup great speaker",
    ]
    neg_phrases = [
        "not good broken device",
        "not good stopped working fast",
        "not good terrible sound broken",
        "terrible device not work",
        "stopped working not good",
        "broken speaker not work",
        "not good never buy again",
        "terrible quality not work",
        "not good broken fast",
        "not work terrible device",
    ]
    train_df = pd.DataFrame(
        {
            "cleaned_text": pos_phrases * 2 + neg_phrases * 2,
            "feedback": [1] * (len(pos_phrases) * 2) + [0] * (len(neg_phrases) * 2),
        }
    )
    test_df = pd.DataFrame(
        {
            "cleaned_text": pos_phrases[:5] + neg_phrases[:5],
            "feedback": [1] * 5 + [0] * 5,
        }
    )
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    vectorizer.fit(train_df["cleaned_text"].tolist())
    return train_df, test_df, vectorizer


def test_evaluate_models_selection_and_artifact_export(tmp_path: Path) -> None:
    train_df, test_df, vectorizer = _synthetic_splits()
    result = evaluate_models(
        train_df,
        test_df,
        vectorizer,
        cv_folds=3,
        random_state=42,
        svc_calibration_cv=3,
    )
    assert len(result.evaluations) == 4
    assert tuple(ev.name for ev in result.evaluations) == MODEL_NAMES
    assert sum(1 for ev in result.evaluations if ev.selected) == 1
    assert not isinstance(result.best_estimator, Pipeline)

    expected_best = max(result.evaluations, key=lambda ev: (ev.cv_macro_f1, ev.cv_roc_auc))
    assert result.selected_name == expected_best.name

    model_path = save_best_model(result.best_estimator, tmp_path / "best_model.joblib")
    reloaded = load_best_model(model_path)
    x_probe = vectorizer.transform(["great speaker love sound", "not good broken device"])
    probs = reloaded.predict_proba(x_probe)
    assert probs.shape == (2, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)

    csv_path, md_path = export_comparison_artifacts(
        result,
        csv_path=tmp_path / "comparison.csv",
        md_path=tmp_path / "comparison.md",
    )
    assert csv_path.exists()
    assert md_path.exists()
    loaded_csv = pd.read_csv(csv_path)
    assert len(loaded_csv) == 4
    assert result.selected_display_name in md_path.read_text(encoding="utf-8")


def test_model_error_handling(tmp_path: Path) -> None:
    train_df, test_df, vectorizer = _synthetic_splits()

    with pytest.raises(InvalidArgumentError):
        build_classifiers(svc_calibration_cv=1)

    with pytest.raises(InvalidArgumentError):
        evaluate_models(train_df, test_df, vectorizer, cv_folds=1)

    with pytest.raises(InputNotFoundError):
        load_saved_vectorizer(tmp_path / "missing.joblib")

    bad_vec = tmp_path / "bad_vec.joblib"
    save_artifact({"not": "vectorizer"}, bad_vec)
    with pytest.raises(MalformedDataError):
        load_saved_vectorizer(bad_vec)

    with pytest.raises(EmptyDataError):
        evaluate_models(pd.DataFrame(), test_df, vectorizer)

    with pytest.raises(MissingColumnError):
        evaluate_models(pd.DataFrame({"wrong": ["a"]}), test_df, vectorizer)
