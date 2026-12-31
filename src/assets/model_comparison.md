# RevNLP 4-Classifier Sentiment Benchmark

**Selected Production Model**: `Logistic Regression` (`logistic_regression`)

| Model | Selected | CV Macro-F1 | CV Neg-F1 | CV ROC-AUC | Test Acc | Test Macro-F1 | Test Neg-F1 | Test ROC-AUC | CV-Test Gap | Train-CV Gap |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | Yes | 0.7782 +/- 0.0353 | 0.6001 | 0.9281 | 0.9011 | 0.7302 | 0.5155 | 0.9314 | +0.0480 (ok) | +0.1523 (overfit) |
| Calibrated Linear SVM |  | 0.7442 +/- 0.0549 | 0.5247 | 0.9279 | 0.9179 | 0.6869 | 0.4179 | 0.9166 | +0.0574 (warn) | +0.2475 (overfit) |
| Complement Naive Bayes |  | 0.7184 +/- 0.0160 | 0.4900 | 0.9155 | 0.9116 | 0.7258 | 0.5000 | 0.9142 | -0.0074 (ok) | +0.1723 (overfit) |
| Multinomial Naive Bayes |  | 0.5012 +/- 0.0218 | 0.0464 | 0.9155 | 0.9158 | 0.5018 | 0.0476 | 0.9142 | -0.0006 (ok) | +0.2003 (overfit) |
