# Model Cards

## A. English benchmark model (LIAR2), real results
| | |
|---|---|
| Type | Word + char TF-IDF + style features → calibrated Linear SVM (C = 0.1), selected on validation from NB / LR / SVM with a small hyperparameter search |
| Threshold | 0.58 (maximises validation macro-F1) |
| File | `models/liar2_model.joblib` (created by `kfn benchmark`) |
| Test (2,296 claims) | macro-F1 **0.695** (95% CI 0.676–0.713) · ROC-AUC **0.776** · accuracy 0.697 · precision (fake) 0.776 · recall (fake) 0.667 |
| Baselines | majority class macro-F1 0.366 · bag-of-words LR 0.684 |
| Known behaviour | Relies on topic words and names that fact-checkers often rated false (topic and selection bias). Confident mistakes include true claims phrased like viral rumours |
| Use | Teaching and comparison only: it estimates how claims *like this* were rated, not whether a claim is true |

## B. Khmer Fake News Text Classifier

_Values in `___` come from `reports/metrics.json` after training on the real labelled dataset._

## Model details
| | |
|---|---|
| Type | scikit-learn Pipeline: word TF-IDF + char TF-IDF + style features → best of {Complement NB, Logistic Regression, calibrated Linear SVM} |
| Selected model | ___ |
| Decision threshold | ___ (chosen on out-of-fold predictions) |
| Version / date | ___ |
| File | `models/text_model.joblib` (pipeline + threshold + metadata) |

## Intended use
- ✅ Give a **risk hint** to a person reviewing a post, together with similar debunked claims
- ✅ Teaching and research on Khmer NLP
- ❌ Automatic removal of posts, or blocking or judging people
- ❌ Deciding what is true about political events or opinions

## Training data
See [DATA_CARD.md](DATA_CARD.md). ___ posts, held-out test set of ___ posts (20%, stratified, seed 42).

## Metrics (fake = positive class)

| Split | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| 5-fold CV (train) | ___ ± ___ | ___ | ___ | – | – |
| Held-out test | ___ | ___ | ___ | ___ | ___ |

**Accuracy by source (test):** ___

## Explainability
- Global: the top-weighted words and style signals are listed in `reports/text_model_report.md`.
- Local: leave-one-word-out contribution, in log-odds, for each post in the app and CLI.

## Limitations
- Learns **surface patterns** of misinformation, not facts, so a well-written false claim can score low.
- News *about* scams shares vocabulary with scams, so false positives are possible (check `test_mistakes.csv`).
- Trained on a small dataset from a specific period, so expect a drop on new topics. Retrain regularly.
- Khmer segmentation errors propagate (character n-grams reduce the impact).

## Ethical considerations
"Fake news" labels can be misused against legitimate speech. This model is restricted to **verifiable factual claims**, always shows its evidence (matched fact-checks) and its reasons, and leaves the final decision to a human.

## Demo version note
Versions trained with `is_demo = True` data (synthetic posts) report near-perfect scores that **do not reflect real performance**. The app and reports show a warning in that case.
