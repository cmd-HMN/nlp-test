<div align="center">

# `src.data` — Dataset Ingestion, Cleaning & Audit

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](../../.python-version)
[![Rows Clean](https://img.shields.io/badge/Clean_Reviews-2,375-0f766e)](../../data/clean/reviews_clean.csv)
[![Leakage Guard](https://img.shields.io/badge/Rating_Leakage-Audited-be123c)](#rating-to-feedback-leakage-audit)

[Root](../../README.md) · **Data** · [Preprocess](../preprocess/README.md) · [Model](../model/README.md) · [Common](../common/README.md)

</div>

---

## CLI Commands

| Subcommand | Purpose |
| :--- | :--- |
| `uv run python -m src.data run` | Clean dataset, compute audit metrics, render 4 PNG charts, and write fragment + README |
| `uv run python -m src.data download` | Download Amazon reviews ZIP from Kaggle and extract raw CSV |
| `uv run python -m src.data clean` | Run 5-step cleaning pipeline and write `data/clean/reviews_clean.csv` |
| `uv run python -m src.data analyze` | Run class balance, review length, and rating-leakage audit |
| `uv run python -m src.data plot` | Render all 4 data diagnostic charts to `src/assets/` |
| `uv run python -m src.data report` | Regenerate `src/assets/fragments/data.md` and `src/data/README.md` |

---

## Data Cleaning Funnel

| Stage | Rows / Metric | Notes |
| :--- | ---: | :--- |
| Raw Input | 3,150 | Memory: 0.59 MB |
| Dropped Blank / Empty | -89 | Missing raw text or empty after NLP clean |
| Dropped Invalid Ranges | -0 | Rating outside [1, 5] or feedback not in {0, 1} |
| Dropped Exact Duplicates | -686 | Exact duplicates across raw columns |
| Clean Output | 2,375 | Memory: 1.01 MB |

### Cleaning Audit Log

| Step | Issue | Action | Rows Affected |
| :--- | :--- | :--- | ---: |
| 1_normalize_strings | Missing or whitespace-only 'verified_reviews' | Dropped rows with blank raw review text | 80 |
| 4_deduplicate_and_clean | Exact duplicate review records across raw columns | Retained first occurrence and dropped duplicates | 686 |
| 4_deduplicate_and_clean | Reviews reduced to empty text after NLP cleaning | Dropped punctuation-only or stopword-only reviews | 9 |
| 5_cast_dtypes | Compact analytical schema and memory footprint | Cast rating/feedback/counts and categorical variation | 2,375 |

## Class Balance & Review Length Statistics

- **Positive (`feedback=1`)**: 2,170 (91.37%)
- **Negative (`feedback=0`)**: 205 (8.63%)
- **Imbalance Ratio**: 10.59:1
- **Length Mann-Whitney U p-value**: < 0.0001

| Segment | Reviews | Mean Words | Median Words | P95 Words | Max Words |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Overall | 2,375 | 12.5 | 7.0 | 40.3 | 240 |
| Positive (1) | 2,170 | 11.7 | 7.0 | 38.0 | 240 |
| Negative (0) | 205 | 20.9 | 15.0 | 62.6 | 141 |

## Rating-to-Feedback Leakage Audit

> CRITICAL: 'rating' maps deterministically to 'feedback' (1-2 -> 0, 3-5 -> 1). Exclude 'rating' from model features to prevent target leakage.

- **Deterministic Mapping Rate (`1-2 -> 0`, `3-5 -> 1`)**: 100.00%
- **Spearman Rank Correlation (`rho`)**: 0.6206

| Star Rating | Feedback = 0 (Negative) | Feedback = 1 (Positive) |
| ---: | ---: | ---: |
| 1 | 129 | 0 |
| 2 | 76 | 0 |
| 3 | 0 | 106 |
| 4 | 0 | 340 |
| 5 | 0 | 1,724 |

## Top Variations & Vocabulary

| Variation | Reviews | Positive % | Negative % | Mean Rating |
| :--- | ---: | ---: | ---: | ---: |
| Configuration: Fire TV Stick | 333 | 92.5% | 7.5% | 4.61 |
| Black Plus | 261 | 89.7% | 10.3% | 4.38 |
| Black | 257 | 86.8% | 13.2% | 4.25 |
| Black Show | 255 | 93.3% | 6.7% | 4.49 |
| Black Dot | 247 | 93.1% | 6.9% | 4.47 |
| Black Spot | 234 | 87.2% | 12.8% | 4.33 |
| Charcoal Fabric | 218 | 97.2% | 2.8% | 4.73 |
| White Spot | 104 | 91.3% | 8.7% | 4.40 |
| White Dot | 90 | 94.4% | 5.6% | 4.48 |
| White | 87 | 83.9% | 16.1% | 4.22 |

- **Top Positive Tokens**: `love` (739), `not` (609), `echo` (580), `great` (550), `alexa` (442), `like` (350), `music` (347), `use` (345), `works` (289), `easy` (269)
- **Top Negative Tokens**: `not` (239), `echo` (83), `does` (58), `amazon` (57), `device` (50), `alexa` (45), `no` (43), `work` (42), `just` (39), `like` (37)

## Visual Diagnostics

![Sentiment Word Clouds](../assets/sentiment_wordclouds.png)

![Class Distribution](../assets/class_distribution.png)

![Review Length Distribution](../assets/review_length_distribution.png)

![Variation Sentiment Rates](../assets/variation_sentiment_rates.png)

---

## License

Licensed under the [MIT License](../../LICENSE).
