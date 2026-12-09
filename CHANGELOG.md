# Changelog

Format based on [Keep a Changelog](https://keepachangelog.com/); versions follow [SemVer](https://semver.org/).

## [Unreleased]
- Labelled dataset collection (see docs/PROCESS.md, phase 2)

## [0.4.1] - 2026-12-09
### Changed
- README restructured to the standard ML-project format (Papers with Code / NeurIPS checklist): results table with reproduce command, dataset, methodology, experiments, error analysis, training/evaluation, pre-trained models, inference, references
- README redesigned as a visual landing page: designed banner, demo GIF, results and pipeline graphics, a 2×2 feature gallery, and the details folded away
### Added
- Banner, results and pipeline graphics in light and dark versions (shown automatically to match the reader's GitHub theme)
- `assets/demo.gif`, framed feature screenshots, `assets/social-preview.png` (1280×640 for link previews)

## [0.4.0] - 2026-12-09
### Added
- **Sachak web app** (`web/`): React 19 + strict TypeScript + Vite + Tailwind CSS 4 + Lucide icons. Analyze page with gauge, in-text word highlights, warning signals and matched debunks; image forensics with drag-and-drop and an ELA compare slider; model-performance dashboard (CIs, ROC curve, confusion matrix, leakage, selection bias, drift); methodology page; dark mode; responsive layout
- **FastAPI backend** (`src/khmer_fakenews/api.py`) with OpenAPI docs; `kfn serve`
- Per-word signed impacts in predictions; confusion matrix and ROC points in the benchmark report
- 6 API tests (30 total); CI job that type-checks and builds the web app; multi-stage Dockerfile that respects `$PORT`
### Removed
- Streamlit app (replaced by the web app)

## [0.3.0] - 2026-12-09
### Added
- LIAR2 benchmark (`kfn benchmark`): majority and bag-of-words baselines, NB / LR / SVM with validation hyperparameter search, bootstrap 95% CIs, leakage audit of speaker history, per-context and temporal-drift experiments, report and figures
- English benchmark model selectable in the app and via `kfn predict --model liar2`
- Notebook 05 (benchmark walkthrough); 5 new tests (24 total)
- README results with real numbers and charts
### Changed
- Metrics include macro-F1; threshold search accepts macro averaging
- Interview notes moved out of the public repo

## [0.2.0] - 2026-12-09
### Added
- `khmer_fakenews` package with `kfn` CLI (`demo`, `get-news`, `collect-factchecks`, `build-dataset`, `train`, `predict`, `match`, `check-image`, `info`, `app`)
- Central `configs/config.yaml`
- Threshold tuning on out-of-fold predictions, per-source bias check, `metrics.json`, markdown report
- Leave-one-word-out explanations in log-odds
- Streamlit app with post, photo and model-report tabs
- Notebooks: EDA, modelling, image forensics, XLM-R fine-tuning (Colab)
- Optional XLM-RoBERTa fine-tuning module
- 19 pytest tests, GitHub Actions CI, Dockerfile, Makefile
- Docs: process plan, labelling guidelines, data card, model card, architecture, interview prep, dev log

## [0.1.0] - 2026-12-08
### Added
- Prototype scripts: real news download, demo seed, TF-IDF classifiers, claim matcher, pHash and ELA, simple app
