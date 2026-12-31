## Stratified Train/Test Split (seed=42, test_size=0.20)

| Split | Rows | Positive (1) | Negative (0) | Positive Rate |
| :--- | ---: | ---: | ---: | ---: |
| Train (80%) | 1,900 | 1,736 | 164 | 91.37% |
| Test (20%) | 475 | 434 | 41 | 91.37% |
| Total | 2,375 | 2,170 | 205 | 91.37% |

## Vectorizer Design & Literature Rationale

The production feature extractor fits strictly on `data/splits/train.csv` with `ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_df=0.95`, `max_features=5000`, and `norm='l2'`, yielding **3,522 vocabulary features** and **26,457 non-zero train entries**.

- **Sublinear TF-IDF with L2 Normalization** (*Salton & Buckley, 1988*): Replaces raw term frequency with `1 + log(tf)` so repeated words in long reviews do not overwhelm discriminative sentiment cues, while L2 normalization equalizes short and long review vectors.
- **Unigram + Bigram Features with Preserved Negations** (*Wang & Manning, 2012*): Combining unigrams with bigrams captures negation polarity flips such as `not work`, `not buy`, and `not good`, which unigram bag-of-words models conflate with positive tokens.

## Leak-Free Vectorizer Ablation (Stratified CV)

| Vectorizer | N-Grams | Sublinear TF | Vocab | Density | CV Macro-F1 | CV Neg-F1 | CV ROC-AUC |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| CountVectorizer (1,1) | (1, 1) | No | 1,627 | 0.632% | 0.7619 | 0.5670 | 0.8939 |
| TF-IDF (1,1) | (1, 1) | No | 1,627 | 0.632% | 0.7668 | 0.5821 | 0.9299 |
| TF-IDF (1,2) | (1, 2) | No | 3,522 | 0.395% | 0.7750 | 0.5953 | 0.9273 |
| Sublinear TF-IDF (1,2) | (1, 2) | Yes | 3,522 | 0.395% | 0.7782 | 0.6001 | 0.9281 |

## Top Class-Discriminative TF-IDF N-Grams

| Rank | Positive N-Gram (Contrast) | Negative N-Gram (Contrast) |
| ---: | :--- | :--- |
| 1 | `love` (0.0694) | `not` (0.0713) |
| 2 | `great` (0.0389) | `no` (0.0268) |
| 3 | `easy` (0.0238) | `work` (0.0252) |
| 4 | `works` (0.0195) | `does not` (0.0247) |
| 5 | `works great` (0.0160) | `does` (0.0232) |
| 6 | `like` (0.0139) | `amazon` (0.0211) |
| 7 | `easy set` (0.0131) | `not work` (0.0207) |
| 8 | `good` (0.0118) | `did not` (0.0200) |
| 9 | `set` (0.0115) | `did` (0.0190) |
| 10 | `perfect` (0.0101) | `working` (0.0172) |

## Preprocessing Diagnostics

![Top TF-IDF N-Grams](../assets/top_tfidf_ngrams.png)

![Vectorizer Ablation](../assets/vectorizer_ablation.png)
