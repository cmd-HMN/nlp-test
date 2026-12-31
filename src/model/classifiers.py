from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC

from src.common.errors import InvalidArgumentError

MODEL_NAMES: tuple[str, ...] = (
    "logistic_regression",
    "calibrated_linear_svc",
    "complement_nb",
    "multinomial_nb",
)

DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "calibrated_linear_svc": "Calibrated Linear SVM",
    "complement_nb": "Complement Naive Bayes",
    "multinomial_nb": "Multinomial Naive Bayes",
}


def build_classifiers(
    *,
    random_state: int = 42,
    svc_calibration_cv: int = 5,
) -> dict[str, BaseEstimator]:
    if random_state < 0:
        raise InvalidArgumentError(f"random_state must be >= 0, got {random_state}.")
    if svc_calibration_cv < 2:
        raise InvalidArgumentError(f"svc_calibration_cv must be >= 2, got {svc_calibration_cv}.")
    return {
        "logistic_regression": LogisticRegression(
            alpha=0.5,
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "calibrated_linear_svc": CalibratedClassifierCV(
            estimator=LinearSVC(
                C=1.0,
                class_weight="balanced",
                random_state=random_state,
                max_iter=2000,
            ),
            cv=svc_calibration_cv,
            method="sigmoid",
        ),
        "complement_nb": ComplementNB(alpha=0.5),
        "multinomial_nb": MultinomialNB(alpha=0.5),
    }
