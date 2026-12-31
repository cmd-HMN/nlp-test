<div align="center">

# RevNLP

**Amazon customer review sentiment analysis — negation-preserving text cleaning, leak-free sublinear TF-IDF (1, 2) vectorization, 4-classifier 5-fold CV benchmarking, and an interactive Streamlit dashboard.**

[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](.python-version)
[![Streamlit 1.42+](https://img.shields.io/badge/Streamlit-1.42%2B-FF4B4B?logo=streamlit&logoColor=white)](app.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e)](LICENSE)
[![Tests: 44 passing](https://img.shields.io/badge/Tests-44_passing-16a34a)](src/tests/)
[![Pyright: 0 errors](https://img.shields.io/badge/Pyright-0_errors-1d4ed8)](pyproject.toml)

[**More About RevNLP**](#more-about-revnlp) | [**Streamlit Dashboard**](#streamlit-dashboard) | [**Installation**](#installation) | [**Getting Started**](#getting-started) | [**Results**](#results) | [**CLI Reference**](#cli-reference) | [**Exit Codes**](#exit-codes) | [**Testing**](#testing) | [**References**](#references) | [**License**](#license)

**Root** · [Data](src/data/README.md) · [Preprocess](src/preprocess/README.md) · [Model](src/model/README.md) · [Common](src/common/README.md)

</div>

---

- **Leak-Free End-to-End NLP Pipeline**: Automates Kaggle Amazon Alexa review ingestion, 5-step negation-preserving text cleaning (`didn't -> did not`), stratified 80/20 splitting, sublinear TF-IDF `(1, 2)` vectorization fitted strictly on training data, and 4-classifier Stratified 5-Fold CV benchmarking.
- **Production-Ready Serving & Verification**: Exports calibrated `Logistic Regression` + `TfidfVectorizer` artifacts (`models/`), powers a 3-page Streamlit dashboard (`app.py`) sharing the exact same `clean_review_text` boundary, and passes 44 automated tests, strict Pyright type checking, and Ruff linting.

---

## More About RevNLP

| Resource | Path | Purpose |
| :--- | :--- | :--- |
| **Data Module Guide** | [`src/data/README.md`](src/data/README.md) | Kaggle downloader, 5-step cleaning audit, class balance, and rating-leakage diagnostics |
| **Preprocess Module Guide** | [`src/preprocess/README.md`](src/preprocess/README.md) | Stratified 80/20 split, leak-free sublinear TF-IDF `(1, 2)`, and 4-vectorizer CV ablation |
| **Model Module Guide** | [`src/model/README.md`](src/model/README.md) | 4-classifier Stratified 5-Fold CV & holdout benchmark, ROC curves, and confusion matrices |
| **Common Primitives Guide** | [`src/common/README.md`](src/common/README.md) | Typed exit-code errors, negation-aware cleaner, atomic IO, plotting, and report assembler |
| **Streamlit Dashboard** | [`app.py`](app.py) | 3-page interactive sentiment dashboard (`Home`, `Data Overview`, `Sentiment Predictor`) |
| **Saved Production Model** | [`models/best_model.joblib`](models/best_model.joblib) | Selected class-balanced `LogisticRegression` (`alpha=0.5`, Holdout ROC-AUC `0.9314`) |
| **Saved Production Vectorizer** | [`models/tfidf_vectorizer.joblib`](models/tfidf_vectorizer.joblib) | Leak-free `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` (`3,522` features) |
| **Flagship Deliverable Notebook** | [`notebooks/week5_nlp.ipynb`](notebooks/week5_nlp.ipynb) | Executed end-to-end Week 5 NLP notebook with inline plots and live sanity predictions |
| **Modular Stage Notebooks** | [`d.ipynb`](notebooks/data/d.ipynb) · [`p.ipynb`](notebooks/preprocess/p.ipynb) · [`ms.ipynb`](notebooks/models/ms.ipynb) | Executed per-stage notebooks for data audit, TF-IDF ablation, and model benchmarking |

---

## Streamlit Dashboard

Launch the interactive 3-page sentiment dashboard locally:

```bash
uv run streamlit run app.py
```

Or with a standard virtual environment:

```bash
streamlit run app.py
```

- **Home**: Executive KPI cards (`2,375` clean reviews, `91.4%` positive share, `Logistic Regression`, `0.9314` Holdout ROC-AUC), 3-stage pipeline architecture overview, 4-classifier benchmark table, and cleaned review preview.
- **Data Overview**: Class-imbalance KPIs (`2,170` positive vs `205` negative), Star Rating vs Feedback distribution, side-by-side Positive & Negative Word Clouds, review word-count distribution, and top class-discriminative TF-IDF n-grams.
- **Sentiment Predictor**: Curated quick-load presets (`Positive Praise`, `Negative Defect`, `Negation Trap`), free-text review box with blank/punctuation validation, live calibrated sentiment prediction + confidence bar, and matched vocabulary n-grams transparency.

![RevNLP Home Dashboard](src/assets/dashboard_home.png)

![RevNLP Data Overview & Word Clouds](src/assets/dashboard_data_overview.png)

![RevNLP Live Sentiment Predictor](src/assets/dashboard_predictor.png)

---

## Installation

### Using `uv` (Recommended)

```bash
git clone <repo-url>
cd nlp
uv sync
```

### Using `venv` + `pip`

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Getting Started

Run the full reproducible pipeline (`data -> preprocess -> model`) in one command:

```bash
uv run revnlp all
```

Or execute individual stages:

```bash
uv run revnlp data run
uv run revnlp preprocess run
uv run revnlp model run
uv run streamlit run app.py
```

---

## Results

### Data Cleaning & Rating-Leakage Audit

- **Cleaning Funnel** (`data/raw/amazon_reviews.csv` -> `data/clean/reviews_clean.csv`): **3,150** raw reviews -> **2,375** clean unique reviews (**89** blank/punctuation-only rows dropped; **686** exact duplicates removed; **0** invalid numeric range rows).
- **Class Imbalance**: **2,170** positive (`91.37%`) vs **205** negative (`8.63%`) — a **10.59:1** imbalance ratio. Negative reviews are significantly longer (median `15.0` vs `7.0` cleaned words, Mann-Whitney U `p < 0.0001`).
- **Rating-Leakage Guard**: `rating` maps **100.00%** deterministically to `feedback` (`1-2 -> 0`, `3-5 -> 1`; Spearman `ρ = 0.6206`), so `rating` is strictly excluded from all modeling features.

![Positive vs Negative Sentiment Word Clouds](src/assets/sentiment_wordclouds.png)

### Vectorizer Ablation (Stratified 5-Fold CV on Training Split, 1,900 rows)

| Vectorizer | N-Grams | Sublinear TF | Vocabulary | CV Macro-F1 | CV Neg-F1 | CV ROC-AUC |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| CountVectorizer (1,1) | `(1, 1)` | No | 1,627 | 0.7619 | 0.5670 | 0.8939 |
| TF-IDF (1,1) | `(1, 1)` | No | 1,627 | 0.7668 | 0.5821 | 0.9299 |
| TF-IDF (1,2) | `(1, 2)` | No | 3,522 | 0.7750 | 0.5953 | 0.9273 |
| **Sublinear TF-IDF (1,2)** | **`(1, 2)`** | **Yes** | **3,522** | **0.7782** | **0.6001** | **0.9281** |

### 4-Classifier Benchmark (Stratified 5-Fold CV + Holdout Test, 475 rows)

| Model | Selected | CV Macro-F1 | CV Neg-F1 | CV ROC-AUC | Test Acc | Test Macro-F1 | Test Neg-F1 | Test ROC-AUC |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **Yes** | **0.7782 +/- 0.0353** | **0.6001** | **0.9281** | **0.9011** | **0.7302** | **0.5155** | **0.9314** |
| Calibrated Linear SVM | | 0.7442 +/- 0.0549 | 0.5247 | 0.9279 | 0.9179 | 0.6869 | 0.4179 | 0.9166 |
| Complement Naive Bayes | | 0.7184 +/- 0.0160 | 0.4900 | 0.9155 | 0.9116 | 0.7258 | 0.5000 | 0.9142 |
| Multinomial Naive Bayes | | 0.5012 +/- 0.0218 | 0.0464 | 0.9155 | 0.9158 | 0.5018 | 0.0476 | 0.9142 |

Balanced **Logistic Regression** is selected strictly by 5-fold CV Macro-F1 (`0.7782`), delivering a **10.8x** minority Negative-F1 lift over standard Multinomial Naive Bayes (`0.5155` vs `0.0476`) while maintaining `0.9314` Holdout ROC-AUC and calibrated class probabilities.

![Model Performance Comparison](src/assets/model_comparison.png)

![Per-Model Holdout Confusion Matrices](src/assets/confusion_matrices.png)

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `uv run revnlp --help` | Show unified CLI usage and available commands |
| `uv run revnlp all` | Execute `data -> preprocess -> model` sequentially (short-circuits on non-zero exit) |
| `uv run python -m src.data run` | Clean raw dataset, run EDA & leakage audit, render 4 PNGs, and write data reports |
| `uv run python -m src.preprocess run` | Create stratified 80/20 splits, fit TF-IDF `(1, 2)`, run CV ablation, and render 2 PNGs |
| `uv run python -m src.model run` | Benchmark 4 classifiers, export `models/best_model.joblib`, render 5 PNGs, and write reports |
| `uv run python -m src.common.report` | Assemble stage markdown fragments (`data.md`, `preprocess.md`, `model.md`) into one report |

---

## Exit Codes

| Code | Name | Description |
| ---: | :--- | :--- |
| `0` | `Success` | Pipeline completed without error. |
| `2` | `InvalidArgumentError` | Invalid CLI argument or configuration value. |
| `3` | `InputNotFoundError` | Required input file or directory does not exist. |
| `4` | `EmptyDataError` | Input dataset is empty or contains no usable rows. |
| `5` | `MalformedDataError` | Input file is corrupted, unreadable, or malformed. |
| `6` | `MissingColumnError` | Required dataset column is missing. |
| `7` | `AnalysisError` | Analytical computation or model training failed. |
| `8` | `ReportWriteError` | Failed to write output report or artifact. |
| `9` | `TransformError` | Data transformation or preprocessing step failed. |
| `99` | `UnexpectedError` | Unhandled unexpected pipeline error. |

---

## Testing

```bash
uv run pytest src/tests -v
uv run pyright
uv run ruff check src app.py
```

The automated test suite verifies all 44 unit, CLI, Streamlit `AppTest`, strict layered-import, exit-code registry, and zero-comment/zero-docstring hygiene checks.

---

## References

1. **Pang, B., Lee, L., & Vaithyanathan, S. (2002).** *Thumbs up? Sentiment Classification using Machine Learning Techniques.* Proceedings of EMNLP 2002, pp. 79–86. [https://aclanthology.org/W02-1011/](https://aclanthology.org/W02-1011/) — Motivates benchmarking regularized linear classifiers against generative Naive Bayes baselines on review polarity.
2. **Wang, S., & Manning, C. D. (2012).** *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification.* Proceedings of ACL 2012, Vol. 2, pp. 90–94. [https://aclanthology.org/P12-2018/](https://aclanthology.org/P12-2018/) — Demonstrates why unigram + bigram linear models capture negation flips (`not good`, `not work`) in short product reviews.
3. **Salton, G., & Buckley, C. (1988).** *Term-weighting approaches in automatic text retrieval.* Information Processing & Management, 24(5), 513–523. [https://doi.org/10.1016/0306-4573(88)90021-0](https://doi.org/10.1016/0306-4573(88)90021-0) — Theoretical basis for sublinear term-frequency scaling (`1 + log(tf)`) with L2 document normalization in `TfidfVectorizer`.
4. **Rennie, J. D., Shih, L., Teevan, J., & Karger, D. R. (2003).** *Tackling the Poor Assumptions of Naive Bayes Text Classifiers.* Proceedings of ICML 2003, pp. 616–623. — Introduces Complement Naive Bayes to counter the class-imbalance skew that collapses Multinomial Naive Bayes.
5. **McAuley, J., & Leskovec, J. (2013).** *Hidden Factors and Hidden Topics: Understanding Rating Dimensions with Review Text.* Proceedings of ACM RecSys 2013, pp. 165–172. [https://doi.org/10.1145/2507157.2507163](https://doi.org/10.1145/2507157.2507163) — Connects Amazon product review text modeling with star-rating polarity structure and motivates auditing rating-to-feedback leakage.

---

## License

Licensed under the [MIT License](LICENSE).
