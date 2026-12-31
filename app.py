from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from src.common.text import clean_review_text
from src.common.validation import as_series

APP_TITLE: str = "RevNLP — Amazon Review Sentiment Dashboard"
PAGES: tuple[str, str, str] = ("Home", "Data Overview", "Sentiment Predictor")

REPO_ROOT: Path = Path(__file__).resolve().parent
CLEAN_DATA_PATH: Path = REPO_ROOT / "data/clean/reviews_clean.csv"
COMPARISON_CSV_PATH: Path = REPO_ROOT / "src/assets/model_comparison.csv"
VECTORIZER_PATH: Path = REPO_ROOT / "models/tfidf_vectorizer.joblib"
MODEL_PATH: Path = REPO_ROOT / "models/best_model.joblib"
ASSETS_DIR: Path = REPO_ROOT / "src/assets"

SAMPLE_REVIEWS: dict[str, str] = {
    "Positive Praise": (
        "Love my Echo Dot! Crisp sound quality, super easy setup, and works great with smart lights."
    ),
    "Negative Defect": (
        "Terrible device, broke after two days and customer support refused to replace it."
    ),
    "Negation Trap": (
        "Not good at all, didn't connect to wifi and stopped working after two weeks."
    ),
}


@st.cache_data
def load_clean_reviews() -> pd.DataFrame:
    return pd.read_csv(CLEAN_DATA_PATH)


@st.cache_data
def load_model_comparison() -> pd.DataFrame:
    return pd.read_csv(COMPARISON_CSV_PATH)


@st.cache_resource
def load_inference_artifacts() -> tuple[Any, Any]:
    return joblib.load(VECTORIZER_PATH), joblib.load(MODEL_PATH)


def predict_sentiment(raw_text: str, vectorizer: Any, model: Any) -> dict[str, Any]:
    cleaned = clean_review_text(raw_text)
    if not cleaned:
        raise ValueError("Please enter a review containing at least one alphabetic word.")
    features = vectorizer.transform([cleaned])
    pred = int(model.predict(features)[0])
    probs = model.predict_proba(features)[0]
    feature_names = vectorizer.get_feature_names_out()
    nonzero_indices = features.nonzero()[1]
    matched_terms = sorted(str(feature_names[idx]) for idx in nonzero_indices)
    return {
        "label": "Positive" if pred == 1 else "Negative",
        "prediction": pred,
        "confidence": float(probs[pred]),
        "prob_positive": float(probs[1]),
        "prob_negative": float(probs[0]),
        "cleaned_text": cleaned,
        "matched_terms": matched_terms,
    }


def _set_sample_review(text: str) -> None:
    st.session_state["review_input"] = text


def _render_home(clean_df: pd.DataFrame, comparison_df: pd.DataFrame) -> None:
    st.title(APP_TITLE)
    st.markdown(
        "End-to-end NLP sentiment analysis on verified Amazon Echo customer reviews — "
        "combining negation-preserving text cleaning, leak-free sublinear TF-IDF `(1, 2)` "
        "vectorization, and a 4-classifier Stratified 5-Fold CV benchmark."
    )

    selected_rows = comparison_df.loc[comparison_df["selected"].astype(bool)]
    best_row = selected_rows.iloc[0] if not selected_rows.empty else comparison_df.iloc[0]
    feedback = as_series(clean_df, "feedback")
    positive_rate = float((feedback == 1).mean()) * 100.0
    neg_count = int((feedback == 0).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clean Unique Reviews", f"{len(clean_df):,}", "from 3,150 raw")
    c2.metric("Positive Review Share", f"{positive_rate:.1f}%", f"{neg_count:,} negative")
    c3.metric("Selected Model", str(best_row["display_name"]), f"CV Macro-F1 {float(best_row['cv_macro_f1']):.4f}")
    c4.metric(
        "Holdout ROC-AUC",
        f"{float(best_row['test_roc_auc']):.4f}",
        f"Macro-F1 {float(best_row['test_macro_f1']):.4f}",
    )

    st.divider()
    st.subheader("Pipeline Architecture")
    s1, s2, s3 = st.columns(3)
    s1.markdown(
        "**1. Negation-Aware Cleaning**\n\n"
        "Deduplicates exact rows, strips HTML/URLs/punctuation, expands contractions "
        "(`didn't -> did not`), and preserves negation operators (`not`, `no`, `never`)."
    )
    s2.markdown(
        "**2. Leak-Free Sublinear TF-IDF (1,2)**\n\n"
        "Fitted strictly on the 80% stratified training split (`1,900` reviews) to extract "
        "`3,522` unigrams and negation-aware bigrams."
    )
    s3.markdown(
        "**3. Balanced Classification**\n\n"
        "Benchmarks 4 linear and Naive Bayes classifiers on Stratified 5-Fold CV Macro-F1, "
        "exporting class-balanced Logistic Regression with calibrated probabilities."
    )

    st.divider()
    st.subheader("4-Classifier Benchmark Summary")
    display_cols = [
        "display_name",
        "selected",
        "cv_macro_f1",
        "cv_neg_f1",
        "cv_roc_auc",
        "test_accuracy",
        "test_macro_f1",
        "test_neg_f1",
        "test_roc_auc",
    ]
    st.dataframe(comparison_df[display_cols], width="stretch", hide_index=True)

    st.subheader("Sample Cleaned Reviews")
    st.dataframe(
        clean_df[["rating", "variation", "verified_reviews", "cleaned_text", "feedback"]].head(8),
        width="stretch",
        hide_index=True,
    )


def _render_data_overview(clean_df: pd.DataFrame) -> None:
    st.title("Data Overview & Exploratory Diagnostics")
    feedback = as_series(clean_df, "feedback")
    pos_count = int((feedback == 1).sum())
    neg_count = int((feedback == 0).sum())
    ratio = pos_count / max(neg_count, 1)

    m1, m2, m3 = st.columns(3)
    m1.metric("Positive Reviews (1)", f"{pos_count:,}", f"{pos_count / len(clean_df) * 100.0:.2f}%")
    m2.metric("Negative Reviews (0)", f"{neg_count:,}", f"{neg_count / len(clean_df) * 100.0:.2f}%")
    m3.metric("Class Imbalance Ratio", f"{ratio:.2f}:1", "Rating excluded (100% leakage)")

    st.subheader("Class & Star Rating Distribution")
    st.image(str(ASSETS_DIR / "class_distribution.png"), width="stretch")

    st.subheader("Positive vs Negative Sentiment Word Clouds")
    st.image(str(ASSETS_DIR / "sentiment_wordclouds.png"), width="stretch")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Review Word-Count Distribution")
        st.image(str(ASSETS_DIR / "review_length_distribution.png"), width="stretch")
    with col_right:
        st.subheader("Top Class-Discriminative TF-IDF N-Grams")
        st.image(str(ASSETS_DIR / "top_tfidf_ngrams.png"), width="stretch")


def _render_predictor(vectorizer: Any, model: Any) -> None:
    st.title("Live Sentiment Predictor")
    st.markdown(
        "Enter an Amazon product review below or load a curated preset. "
        "Input passes through the exact shared `clean_review_text` cleaner and "
        "production `Sublinear TF-IDF (1,2)` + `Logistic Regression` artifacts."
    )

    preset_cols = st.columns(len(SAMPLE_REVIEWS))
    for col, (label, sample_text) in zip(preset_cols, SAMPLE_REVIEWS.items(), strict=True):
        col.button(
            f"Load: {label}",
            key=f"preset_{label.lower().replace(' ', '_')}",
            on_click=_set_sample_review,
            args=(sample_text,),
            width="stretch",
        )

    review_text = st.text_area(
        "Enter an Amazon product review",
        key="review_input",
        height=130,
        placeholder="Example: Didn't connect to wifi and stopped working after two weeks...",
    )

    if st.button("Predict Sentiment", key="predict_btn", type="primary"):
        try:
            result = predict_sentiment(review_text, vectorizer, model)
        except ValueError as exc:
            st.warning(str(exc))
            return

        if result["prediction"] == 1:
            st.success(f"Predicted Sentiment: **Positive** ({result['confidence']:.1%} confidence)")
        else:
            st.error(f"Predicted Sentiment: **Negative** ({result['confidence']:.1%} confidence)")

        st.progress(result["confidence"])

        p1, p2, p3 = st.columns(3)
        p1.metric("Confidence", f"{result['confidence']:.1%}")
        p2.metric("P(Positive)", f"{result['prob_positive']:.1%}")
        p3.metric("P(Negative)", f"{result['prob_negative']:.1%}")

        st.subheader("Preprocessing & Feature Transparency")
        st.code(str(result["cleaned_text"]), language="text")
        matched = list(result["matched_terms"])
        if matched:
            st.markdown("**Matched Vocabulary Terms:** " + ", ".join(f"`{term}`" for term in matched))
        else:
            st.info("No in-vocabulary n-grams matched; prediction relies on the learned class prior.")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.sidebar.title("RevNLP")
    selected_page = st.sidebar.radio("Navigation", PAGES, key="nav_page")
    st.sidebar.divider()
    st.sidebar.caption(
        "Model: Balanced Logistic Regression\n\n"
        "Features: Sublinear TF-IDF (1,2) · 3,522 terms\n\n"
        "Holdout ROC-AUC: 0.9314 · Macro-F1: 0.7302"
    )

    clean_df = load_clean_reviews()
    comparison_df = load_model_comparison()

    if selected_page == "Home":
        _render_home(clean_df, comparison_df)
    elif selected_page == "Data Overview":
        _render_data_overview(clean_df)
    else:
        vectorizer, model = load_inference_artifacts()
        _render_predictor(vectorizer, model)


if __name__ == "__main__":
    main()
