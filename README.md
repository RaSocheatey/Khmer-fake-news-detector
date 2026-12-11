<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
  <img src="assets/banner-light.png" alt="Sachak: Khmer Fake News Detector">
</picture>

<p align="center">
  <a href="https://github.com/RaSocheatey/khmer-fake-news-detector/actions/workflows/ci.yml"><img src="https://github.com/RaSocheatey/khmer-fake-news-detector/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/FastAPI-React-009688?logo=fastapi&logoColor=white" alt="FastAPI + React">
  <img src="https://img.shields.io/badge/license-MIT-22c55e" alt="MIT license">
</p>

**An explainable machine-learning system that flags misleading social-media posts in Khmer and English, explains which words drove the decision, finds stories already debunked by fact-checkers, and detects recycled or edited photos.**

<p align="center">
  <img src="assets/demo.gif" width="860" alt="Demo of the web app">
</p>

## Table of contents

[Overview](#overview) · [Results](#results) · [Dataset](#dataset) · [Methodology](#methodology) · [Experiments](#experiments) · [Installation](#installation) · [Training and evaluation](#training-and-evaluation) · [Pre-trained models](#pre-trained-models) · [Inference](#inference) · [Web app](#web-app) · [Project structure](#project-structure) · [Limitations](#limitations-and-responsible-ai) · [Future work](#future-work) · [References](#references)

---

## Overview

**Problem.** False posts spread quickly on Cambodian Facebook. The Ministry of Information recorded 1,053 fake-news cases by Q3 2025 ([AKP](https://akp.gov.kh/post/detail/350099)), and many were old photos with new captions. Khmer is a low-resource language: there is **no public labelled Khmer fake-news dataset** and few NLP tools.

**Solution.** A binary text classifier (misleading vs. reliable) with word-level explanations, combined with claim matching against known debunks and image forensics. The output is a **risk hint for a human reviewer**, not an automatic verdict.

**Highlights**

- **Benchmark result:** macro-F1 **0.695** (95% CI 0.676–0.713) on 2,296 held-out fact-checked claims, against **0.366** for the majority baseline.
- **Data-quality finding:** detected **label leakage** in the LIAR2 metadata (ROC-AUC 0.91 → 0.80 once corrected).
- **End to end:** data pipeline, experiments, tests and CI, a REST API, and a web app.

## Results

All numbers are from the **held-out test set** (2,296 claims), scored once. Model choice, hyperparameters and decision threshold were selected on the validation set only. Confidence intervals come from 1,000 bootstrap resamples.

| Model                              | Hyperparameter | Test macro-F1 | 95% CI          | ROC-AUC   | Accuracy  |
| ---------------------------------- | -------------- | ------------- | --------------- | --------- | --------- |
| Majority class (always "fake")     | –              | 0.366         | –               | 0.500     | 0.576     |
| Bag of words + Logistic Regression | –              | 0.684         | –               | 0.767     | 0.692     |
| Complement Naive Bayes             | α = 0.1        | 0.686         | 0.667–0.704     | 0.768     | 0.693     |
| Logistic Regression                | C = 1          | 0.695         | 0.677–0.714     | 0.774     | 0.698     |
| **Linear SVM (selected)**          | **C = 0.1**    | **0.695**     | **0.676–0.713** | **0.776** | **0.697** |

**Reproduce this table:** `kfn benchmark` (about 2 minutes on a laptop CPU). The full report is written to `reports/benchmark/report.md`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.png">
  <img src="assets/results-light.png" alt="Results at a glance">
</picture>

**Confusion matrix** (selected model, threshold 0.58)

|                           | Predicted fake | Predicted real |
| ------------------------- | -------------- | -------------- |
| **Actually fake** (1,323) | 882 ✅         | 441            |
| **Actually real** (973)   | 255            | 718 ✅         |

Precision (fake) 0.776 · Recall (fake) 0.667. The threshold favours precision, so a reviewer's time isn't wasted on false alarms.

## Dataset

### LIAR2 (benchmark, used for all reported results)

| Property   | Value                                                                                                                                    |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Source     | [chengxuphd/liar2](https://huggingface.co/datasets/chengxuphd/liar2) (Xu & Kechadi, _IEEE Access_, 2024)                                 |
| Licence    | Apache-2.0                                                                                                                               |
| Size       | 22,962 English claims: 18,369 train / 2,297 validation / 2,296 test (official splits)                                                    |
| Labels     | 6 PolitiFact ratings mapped to binary: _pants-on-fire, false, barely-true_ → **fake (57.7%)**; _half-true, mostly-true, true_ → **real** |
| Input used | Claim text only. Speaker-history columns are excluded (see [leakage](#experiments))                                                      |

### Khmer data (in progress)

| Source                                                                                     | Role                                         | Status                                                        |
| ------------------------------------------------------------------------------------------ | -------------------------------------------- | ------------------------------------------------------------- |
| [KhmerTimes-Summary](https://huggingface.co/datasets/Zedthecodex/KhmerTimes-Summary) (MIT) | Reliable Khmer news, trimmed to post length  | ✅ Used                                                       |
| Khmer posts debunked by [Fact Crescendo Cambodia](https://cambodia.factcrescendo.com)      | Misleading class, each with an evidence link | 🔄 Being labelled ([guidelines](docs/LABELING_GUIDELINES.md)) |
| 40 synthetic posts                                                                         | Placeholder so the pipeline runs end to end  | ⚠️ Demo only. Never used for reported metrics                 |

Data documentation: [Data card](docs/DATA_CARD.md).

## Methodology

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.png">
  <img src="assets/pipeline-light.png" alt="Pipeline overview">
</picture>

| Stage               | What is done                                                                                                                           | Why                                                                                                                             |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| **Preprocessing**   | Remove zero-width characters, normalise Khmer digits and URLs, segment Khmer words with `khmer-nltk`; trim news to its first sentences | Zero-width spaces appear in 81% of a 500-article news sample but rarely in posts, and length differs. Both would leak the label |
| **Features**        | Word 1–2-gram TF-IDF + character 2–4-gram TF-IDF + 9 style signals (urgency, money, "share now", certainty, …)                         | Characters are robust to typos and segmentation errors; style signals are interpretable                                         |
| **Models**          | Complement Naive Bayes, class-weighted Logistic Regression, calibrated Linear SVM                                                      | Strong, fast and explainable baselines for short texts                                                                          |
| **Tuning**          | One key hyperparameter per model and the decision threshold, chosen on validation macro-F1                                             | The test set is never used for decisions                                                                                        |
| **Metrics**         | macro-F1 (primary), ROC-AUC, precision and recall, bootstrap 95% CI                                                                    | Fake is the majority class, so "always fake" already scores F1(fake) = 0.73                                                     |
| **Explainability**  | Leave-one-word-out: change in log-odds when each word is removed                                                                       | Gives per-word red and green highlights and a list of top words                                                                 |
| **Claim matching**  | Character n-gram TF-IDF + cosine similarity against known debunks                                                                      | Repeated false stories are found even when reworded                                                                             |
| **Image forensics** | DCT perceptual hash (Hamming distance ≤ 10/64) + Error Level Analysis                                                                  | Recycled photos survive resizing and compression; ELA hints at edits                                                            |

## Experiments

| Experiment           | Result                                                                                                                                            | Takeaway                                                                          |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| **Baselines**        | Majority 0.366 → bag of words 0.684 → best model 0.695 macro-F1                                                                                   | Most of the gain comes from the text representation                               |
| **Model comparison** | NB, LR and SVM 95% CIs overlap                                                                                                                    | On short claims the features matter more than the algorithm                       |
| **Leakage audit**    | Speaker-history columns contain the claim's own rating in 100% of rows. ROC-AUC: text 0.776, + leaky history **0.908**, + corrected history 0.805 | A suspiciously large jump was leakage. Always audit features before trusting them |
| **Selection bias**   | 93% of fact-checked Facebook posts are rated false; accuracy there 87%, macro-F1 0.65                                                             | Fact-checkers select suspicious posts; report macro-F1, not accuracy              |
| **Temporal drift**   | False claims: 52% (≤ 2020) → 86% (2022–23); a model trained ≤ 2020 gains accuracy only because the base rate moved                                | Date every sample and retrain over time                                           |

**Error analysis.** Two of the most confident mistakes:

| Claim                                                                                    | Fact-checker rating | Model P(fake) | Why it failed                                                          |
| ---------------------------------------------------------------------------------------- | ------------------- | ------------- | ---------------------------------------------------------------------- |
| "Images show COVID-19 victims being buried in mass graves in New York City."             | mostly-true         | 0.92          | Sensational wording resembles hoaxes                                   |
| "Georgia has elected more African-American leaders than any other state in the country." | barely-true         | 0.07          | Calm, factual tone; the model cannot check the claim against real data |

The model learns **how claims are written**, not whether they are true. That's why the system shows evidence and keeps a human in the loop. All mistakes: `reports/benchmark/test_mistakes.csv` · walkthrough: [notebook 05](notebooks/05_benchmark_liar2.ipynb).

## Installation

Requirements: **Python 3.10+**. **Node.js 20+** is needed only for the web app.

```bash
git clone https://github.com/RaSocheatey/khmer-fake-news-detector.git
cd khmer-fake-news-detector
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[app]"                                # dependencies are listed in pyproject.toml
```

Development extras (tests, lint, notebooks): `pip install -e ".[dev,notebooks]"`. Everything in one container: `docker build -t sachak .`

## Training and evaluation

| Goal                                         | Command                                                          | Output                                            |
| -------------------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------- |
| Benchmark: train, tune and evaluate on LIAR2 | `kfn benchmark`                                                  | `models/liar2_model.joblib`, `reports/benchmark/` |
| Khmer pipeline: data → dataset → training    | `kfn demo` (or `kfn get-news`, `kfn build-dataset`, `kfn train`) | `models/text_model.joblib`, `reports/`            |
| Collect fact-checks and images               | `kfn collect-factchecks --images`                                | `data/external/factchecks.csv`                    |
| Run the test suite (30 tests)                | `pytest`                                                         |                                                   |

All parameters (n-gram ranges, hyperparameter grid, thresholds, seed 42) live in [`configs/config.yaml`](configs/config.yaml).

## Pre-trained models

| Model                                  | Data                    | Test macro-F1            | File                                                                                                        |
| -------------------------------------- | ----------------------- | ------------------------ | ----------------------------------------------------------------------------------------------------------- |
| Linear SVM, word + char TF-IDF + style | LIAR2 (English)         | 0.695                    | `liar2_model.joblib` (3.6 MB): [Releases](https://github.com/RaSocheatey/khmer-fake-news-detector/releases) |
| Khmer model                            | Khmer news + demo posts | not reported (demo data) | created by `kfn demo`                                                                                       |

Download a model into `models/`, or train it yourself with the commands above. Models were saved with scikit-learn 1.9.1; use the same version to load them.

## Inference

**Command line**

```console
$ kfn predict --model liar2 "Drinking hot water with lemon every morning cures cancer."
Fake-news risk: 76%  🔴 HIGH
Words behind the score: cancer (35%), hot (34%), drinking (14%), with (10%), lemon (6%)
```

**Python**

```python
from khmer_fakenews.modeling.predict import Predictor

model = Predictor(model="liar2")            # or model="khmer"
pred = model.predict("Drinking hot water with lemon every morning cures cancer.")
print(pred.probability, pred.risk, pred.top_words[:3])
# 0.7558 high [('cancer', 0.354), ('hot', 0.341), ('drinking', 0.144)]
```

**REST API** (`kfn serve`, interactive docs at `/docs`)

```bash
curl -X POST localhost:8000/api/analyze -H "Content-Type: application/json" \
     -d '{"text": "Drinking hot water with lemon cures cancer", "model": "liar2"}'
```

## Web app

The models are served by **FastAPI** and used in **Sachak**, a React + TypeScript web app: `cd web && npm ci && npm run build && cd .. && kfn serve` → http://localhost:8000

<table>
  <tr>
    <td width="50%"><img src="assets/feature_explain.png" alt="Explained risk score"><br><sub><b>Explained risk score:</b> word-level highlights</sub></td>
    <td width="50%"><img src="assets/feature_debunk.png" alt="Signals and debunk matching"><br><sub><b>Warning signals and debunk matching</b> (Khmer post)</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/feature_image.png" alt="Photo forensics"><br><sub><b>Photo forensics:</b> perceptual hash and ELA</sub></td>
    <td width="50%"><img src="assets/feature_performance.png" alt="Performance dashboard"><br><sub><b>Performance dashboard:</b> CIs, ROC, bias checks</sub></td>
  </tr>
</table>

## Project structure

```
├── configs/config.yaml        all parameters (reproducibility)
├── src/khmer_fakenews/
│   ├── text.py                cleaning + Khmer word segmentation
│   ├── features.py            interpretable style signals
│   ├── data/                  data collection and dataset building
│   ├── modeling/              pipelines, training, evaluation, prediction, XLM-R option
│   ├── benchmark/             LIAR2 loader and experiments
│   ├── matching.py            claim matcher
│   ├── vision.py              perceptual hash + ELA
│   ├── api.py                 FastAPI REST API
│   └── cli.py                 `kfn` command-line tool
├── notebooks/                 01 EDA · 02 modelling · 03 image forensics · 04 XLM-R (Colab) · 05 benchmark
├── tests/                     30 pytest tests (CI on every push)
├── web/                       React + TypeScript web app
└── docs/                      process, labelling guidelines, data & model cards, architecture, dev log
```

## Limitations and responsible AI

- **It can't verify truth.** The model learns the writing patterns of claims rated false, including topic and selection biases (e.g. names and topics that fact-checkers often rated false). It gives a hint and shows evidence; a human decides.
- **Domain shift.** LIAR2 is English and US-political, so its scores don't transfer directly to Khmer social media.
- **Scope.** Built for verifiable false factual claims. It must not be used to label opinions, satire or criticism.
- **Images.** Perceptual hashing fails on mirrored or rotated photos (tested), and ELA is a hint, not proof.

Details: [Model card](docs/MODEL_CARD.md) · [Data card](docs/DATA_CARD.md)

## Future work

- [ ] Complete the evidence-backed Khmer dataset (150+ misleading, 300+ reliable posts) and report Khmer results
- [ ] Fine-tune XLM-RoBERTa ([notebook 04](notebooks/04_xlmr_finetune_colab.ipynb)) and compare with the classical models
- [ ] OCR for Khmer text inside images; mirror- and rotation-robust image matching
- [ ] Public live demo

## References

- Xu, C., & Kechadi, M-T. (2024). _An Enhanced Fake News Detection System With Fuzzy Deep Learning._ IEEE Access, 12, 88006–88021. [doi:10.1109/ACCESS.2024.3418340](https://doi.org/10.1109/ACCESS.2024.3418340)
- Wang, W. Y. (2017). _"Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection._ ACL 2017. [doi:10.18653/v1/P17-2067](https://doi.org/10.18653/v1/P17-2067)
- [khmer-nltk](https://github.com/VietHoang1512/khmer-nltk) · [KhmerTimes-Summary](https://huggingface.co/datasets/Zedthecodex/KhmerTimes-Summary) · [Fact Crescendo Cambodia](https://cambodia.factcrescendo.com)

## Author

**Ra Socheatey** · [LinkedIn](https://www.linkedin.com/in/YOUR_PROFILE) · [GitHub](https://github.com/YOUR_GITHUB_USERNAME)

Released under the [MIT License](LICENSE). More documentation: [docs/](docs/) · [Changelog](CHANGELOG.md)
