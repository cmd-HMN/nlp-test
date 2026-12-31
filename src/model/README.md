<div align="center">

# `src.model` — 4-Classifier Benchmark & Model Export

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](../../.python-version)
[![Selected Model](https://img.shields.io/badge/Selected-Logistic_Regression-0f766e)](../../models/best_model.joblib)
[![Test ROC-AUC](https://img.shields.io/badge/Holdout_ROC--AUC-0.9314-1d4ed8)](#4-classifier-sentiment-benchmark)

[Root](../../README.md) · [Data](../data/README.md) · [Preprocess](../preprocess/README.md) · **Model** · [Common](../common/README.md)

</div>

---

## CLI Commands

| Subcommand | Purpose |
| :--- | :--- |
| `uv run python -m src.model run` | Benchmark 4 classifiers, export `models/best_model.joblib`, render 5 PNGs, and write reports |
| `uv run python -m src.model compare` | Run 5-fold CV + holdout benchmark and export CSV/MD comparison tables + best model |
| `uv run python -m src.model plot` | Render all 5 model evaluation charts to `src/assets/` |
| `uv run python -m src.model report` | Regenerate `src/assets/fragments/model.md` and `src/model/README.md` |

---

## 4-Classifier Sentiment Benchmark

**Selected Production Model**: `Logistic Regression` (`logistic_regression`)

| Model | Selected | CV Macro-F1 | CV Neg-F1 | CV ROC-AUC | Test Acc | Test Macro-F1 | Test Neg-F1 | Test ROC-AUC | CV-Test Gap |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | Yes | 0.7782 +/- 0.0353 | 0.6001 | 0.9281 | 0.9011 | 0.7302 | 0.5155 | 0.9314 | +0.0480 (ok) |
| Calibrated Linear SVM |  | 0.7442 +/- 0.0549 | 0.5247 | 0.9279 | 0.9179 | 0.6869 | 0.4179 | 0.9166 | +0.0574 (warn) |
| Complement Naive Bayes |  | 0.7184 +/- 0.0160 | 0.4900 | 0.9155 | 0.9116 | 0.7258 | 0.5000 | 0.9142 | -0.0074 (ok) |
| Multinomial Naive Bayes |  | 0.5012 +/- 0.0218 | 0.0464 | 0.9155 | 0.9158 | 0.5018 | 0.0476 | 0.9142 | -0.0006 (ok) |

## Selected Model Holdout Diagnostics (Logistic Regression)

| Class | Precision | Recall | F1-Score |
| :--- | ---: | ---: | ---: |
| Positive (1) | 0.9618 | 0.9286 | 0.9449 |
| Negative (0) | 0.4464 | 0.6098 | 0.5155 |

- **True Negatives (TN)**: `25` | **False Positives (FP)**: `16`
- **False Negatives (FN)**: `31` | **True Positives (TP)**: `403`

## Metric Priority & Literature Justification

Because the cleaned Amazon Echo review corpus exhibits a **91.4% positive / 8.6% negative** class imbalance, raw accuracy suffers from the majority-class paradox: a classifier predicting mostly positive reviews easily exceeds 91% accuracy while missing almost all negative complaints (as demonstrated by Multinomial Naive Bayes). Model selection therefore prioritizes **5-fold CV Macro-F1** (tie-broken by **CV ROC-AUC**) to enforce balanced precision and recall on the minority negative class:

- **Linear Discriminative Models on High-Dimensional Sparse Text** (*Pang et al., EMNLP 2002*): Regularized linear classifiers (Logistic Regression and Linear SVM) outperform generative Naive Bayes baselines on sentiment polarity when paired with rich lexical n-grams.
- **Unigram + Bigram Linear Sentiment Classification** (*Wang & Manning, ACL 2012*): Class-balanced Logistic Regression over sublinear TF-IDF unigrams and bigrams captures negation polarity flips (`not work`, `not good`, `never buy`) while outputting well-calibrated probabilities.
- **Skew-Corrected Naive Bayes** (*Rennie et al., ICML 2003*): Complement Naive Bayes explicitly corrects the class-frequency skew that collapses standard Multinomial Naive Bayes on imbalanced text corpora.

## Model Evaluation Charts

![All Confusion Matrices](../assets/confusion_matrices.png)

![Selected Model Confusion Matrix](../assets/selected_model_confusion_matrix.png)

![Model Comparison](../assets/model_comparison.png)

![CV vs Test Comparison](../assets/cv_vs_test_comparison.png)

![ROC Curves](../assets/roc_curves.png)

---

## License

Licensed under the [MIT License](../../LICENSE).
