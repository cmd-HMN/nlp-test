from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import load_inference_artifacts, predict_sentiment


def test_predict_sentiment_unit() -> None:
    vectorizer, model = load_inference_artifacts()

    pos = predict_sentiment("Love my Echo Dot! Great sound quality and easy setup.", vectorizer, model)
    assert pos["label"] == "Positive"
    assert pos["prediction"] == 1
    assert pos["prob_positive"] + pos["prob_negative"] == pytest.approx(1.0)
    assert len(pos["matched_terms"]) > 0

    neg = predict_sentiment("Terrible product, broke immediately and wasted my money.", vectorizer, model)
    assert neg["label"] == "Negative"
    assert neg["prediction"] == 0
    assert neg["prob_positive"] + neg["prob_negative"] == pytest.approx(1.0)

    negated = predict_sentiment("Not good at all, stopped working after two weeks.", vectorizer, model)
    assert negated["label"] == "Negative"
    assert negated["prediction"] == 0
    assert "not good" in negated["cleaned_text"]

    with pytest.raises(ValueError, match="alphabetic"):
        predict_sentiment("   !!! 123 ???  ", vectorizer, model)


def test_streamlit_app_navigation_and_predictor() -> None:
    app_path = Path(__file__).resolve().parents[2] / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
    assert list(at.sidebar.radio[0].options) == ["Home", "Data Overview", "Sentiment Predictor"]
    assert len(at.metric) >= 4

    at.sidebar.radio[0].set_value("Data Overview").run()
    assert not at.exception

    at.sidebar.radio[0].set_value("Sentiment Predictor").run()
    assert not at.exception

    at.text_area(key="review_input").set_value(
        "Amazing smart speaker! Love the crisp sound and easy setup."
    )
    at.button(key="predict_btn").click().run()
    assert not at.exception
    assert any("Positive" in item.value for item in at.success)

    at.text_area(key="review_input").set_value(
        "Not good at all, didn't work and stopped working after two days."
    )
    at.button(key="predict_btn").click().run()
    assert not at.exception
    assert any("Negative" in item.value for item in at.error)

    at.text_area(key="review_input").set_value("   ")
    at.button(key="predict_btn").click().run()
    assert not at.exception
    assert len(at.warning) >= 1
