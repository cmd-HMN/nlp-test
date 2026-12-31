from __future__ import annotations

from pathlib import Path

import pytest

from src.common.errors import (
    InputNotFoundError,
    InvalidArgumentError,
    MalformedDataError,
    TransformError,
)
from src.common.io import save_artifact
from src.preprocess.vectorizer import (
    VectorizerConfig,
    build_tfidf_vectorizer,
    extract_top_tfidf_ngrams,
    fit_transform_train_test,
    load_vectorizer,
    run_vectorizer_ablation,
    save_vectorizer,
)


def _corpus() -> tuple[list[str], list[int]]:
    pos = [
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
    neg = [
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
    return pos + neg, [1] * len(pos) + [0] * len(neg)


def test_leak_free_vocabulary_and_bigram_retention(tmp_path: Path) -> None:
    train_texts, y_train = _corpus()
    test_texts = ["testonlytokenxyz not good speaker", "great sound testonlytokenxyz"]

    vec, x_train, x_test = fit_transform_train_test(
        train_texts,
        test_texts,
        config=VectorizerConfig(min_df=2, ngram_range=(1, 2)),
    )
    assert "testonlytokenxyz" not in vec.vocabulary_
    assert "not good" in vec.vocabulary_
    assert x_train.shape is not None
    assert x_test.shape is not None
    assert x_train.shape[0] == len(train_texts)
    assert x_test.shape[0] == len(test_texts)
    assert x_train.shape[1] == x_test.shape[1]

    saved_path = save_vectorizer(vec, tmp_path / "vec.joblib")
    reloaded = load_vectorizer(saved_path)
    assert reloaded.vocabulary_ == vec.vocabulary_

    top_ngrams = extract_top_tfidf_ngrams(vec, x_train, y_train, top_k=5)
    neg_terms = [term for term, _ in top_ngrams[0]]
    pos_terms = [term for term, _ in top_ngrams[1]]
    assert "not good" in neg_terms or "not" in neg_terms
    assert "great" in pos_terms or "speaker" in pos_terms


def test_vectorizer_errors(tmp_path: Path) -> None:
    unfitted = build_tfidf_vectorizer()
    with pytest.raises(TransformError):
        save_vectorizer(unfitted, tmp_path / "unfitted.joblib")

    with pytest.raises(InputNotFoundError):
        load_vectorizer(tmp_path / "missing.joblib")

    wrong_type = tmp_path / "wrong.joblib"
    save_artifact({"not": "a vectorizer"}, wrong_type)
    with pytest.raises(MalformedDataError):
        load_vectorizer(wrong_type)

    with pytest.raises(InvalidArgumentError):
        build_tfidf_vectorizer(VectorizerConfig(ngram_range=(2, 1)))


def test_run_vectorizer_ablation_offline() -> None:
    texts, labels = _corpus()
    rows = run_vectorizer_ablation(texts, labels, cv_folds=3, random_state=42)
    assert len(rows) == 4
    names = [row.name for row in rows]
    assert names == [
        "CountVectorizer (1,1)",
        "TF-IDF (1,1)",
        "TF-IDF (1,2)",
        "Sublinear TF-IDF (1,2)",
    ]
    for row in rows:
        assert row.vocab_size > 0
        assert 0.0 <= row.cv_macro_f1 <= 1.0
        assert 0.0 <= row.cv_roc_auc <= 1.0
        assert isinstance(row.to_dict(), dict)
