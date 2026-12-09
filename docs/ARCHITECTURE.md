# Architecture and Design Decisions

## Data flow

```mermaid
flowchart TD
    subgraph Collect
        N[kfn get-news<br/>KhmerTimes-Summary] -->|real_news.csv| B
        F[kfn collect-factchecks<br/>WordPress JSON API] -->|factchecks.csv| K[(Known false claims)]
        F -->|images| KI[(known_fake_images/)]
        H[Manual labelling<br/>LABELING_GUIDELINES] -->|my_labeled_posts.csv| B
        S[demo_fake_seed.csv<br/>synthetic] -.->|only if &lt;30 real fakes| B
    end
    B[kfn build-dataset<br/>clean · dedupe · balance · segment] -->|dataset.csv| T
    B --> K
    T[kfn train] --> CV[5-fold CV<br/>NB · LR · SVM] --> TH[threshold on<br/>out-of-fold preds] --> TE[single test<br/>evaluation]
    TE --> M[(text_model.joblib)]
    TE --> R[reports/<br/>metrics.json · report.md · figures · mistakes]
```

## Serving

```mermaid
flowchart LR
    B[Browser<br/>React + TypeScript] -- JSON / multipart --> F[FastAPI<br/>/api/*]
    F --> P[Predictor<br/>khmer · liar2]
    F --> CM[ClaimMatcher]
    F --> V[ImageIndex + ELA]
    F --> R[(reports/*.json)]
    F -. serves .-> D[web/dist<br/>static build]
```

| Endpoint | Purpose |
|---|---|
| `GET /api/health`, `GET /api/models` | Status, model cards and metrics |
| `POST /api/analyze` | `{text, model}` → probability, risk, per-word impacts, signals, matched debunks, latency |
| `POST /api/image` | Photo (≤ 8 MB) → pHash matches + ELA heatmap |
| `GET /api/reports/benchmark`, `/khmer` | Metrics for the dashboard |
| `GET /api/examples[/{name}]` | Example photos (path-traversal safe) |

Frontend (`web/`): React 19, strict TypeScript, Vite, Tailwind CSS 4, Lucide icons, self-hosted fonts; a hash router (`#image`, `#performance`, `#about`); no chart library (SVG and HTML charts keep the bundle small, about 90 kB gzipped).

## Modules

| Module | Responsibility | Key functions / classes |
|---|---|---|
| `config.py` | Load `configs/config.yaml`; resolve paths from the project root | `load_config`, `Config.path` |
| `text.py` | Cleaning and Khmer word segmentation | `clean`, `tokenize`, `segment` |
| `features.py` | Interpretable style signals | `style_vector`, `signals_found`, `StyleFeatures` |
| `data/real_news.py` | Download and trim real news | `build_real_news`, `lead` |
| `data/factchecks.py` | Fact-check collection via the WordPress API | `collect`, `parse_post` |
| `data/dataset.py` | Merge, balance and segment | `build_dataset` |
| `modeling/pipelines.py` | Feature union and candidate models | `build_pipeline`, `feature_weights` |
| `modeling/train.py` | CV, threshold, test, artefacts, report | `train` |
| `modeling/evaluate.py` | Metrics and figures | `scores`, `best_threshold`, `per_source` |
| `modeling/predict.py` | Inference and explanations | `Predictor.predict` → `Prediction` |
| `modeling/transformer.py` | Optional XLM-R fine-tuning (GPU) | `main` |
| `matching.py` | Similar debunked claims | `ClaimMatcher.search` |
| `vision.py` | pHash index and ELA | `ImageIndex`, `ela` |
| `benchmark/liar2.py` | Download LIAR2, binary labels, English prep, leakage audit | `load`, `history_leak_rate`, `history_features` |
| `benchmark/run.py` | Baselines, tuning, CIs, leakage, context and drift experiments, report | `run`, `bootstrap_ci` |
| `api.py` | FastAPI app: validation, model loading, endpoints, static web app | `create_app`, `Resources` |
| `cli.py` | `kfn` command | `main` |

## Design decisions (and why)

| Decision | Reason |
|---|---|
| Classic ML first, transformer optional | Small dataset (hundreds of posts): TF-IDF models train in seconds, are explainable and are a strong baseline. XLM-R is compared afterwards on the same split. |
| Word **and** character TF-IDF | Khmer segmentation is imperfect, and Facebook posts have typos. Character n-grams are robust to both. |
| Hand-crafted style features | Make the model's behaviour explainable to non-experts ("urgency", "money", "asks to share"). |
| Strip zero-width spaces | 81% of a 500-article news sample contains U+200B and posts usually don't. Keeping them would leak the label. |
| Trim news to its opening | Stops "long text = real" shortcuts. |
| Balance ≤3 real per fake | Keeps the fake class visible. Class weights handle the rest. |
| F1 of the fake class | Accuracy is misleading on imbalanced data. |
| Threshold from out-of-fold predictions | Avoids tuning on the test set (optimistic bias). |
| Per-source accuracy | Detects models that learn the outlet instead of the content. |
| Leave-one-word-out in log-odds | Model-agnostic, and still informative when probability is ~0% or ~100%. |
| Claim matching beside the classifier | Evidence-based: shows *which* fact-check a post resembles. |
| pHash, not exact file hash | Re-posted photos are resized and re-compressed, so exact hashes never match. |
| Public benchmark (LIAR2) beside the Khmer track | Gives real, reproducible results while Khmer labelling is in progress, and shows the traps (leakage, selection bias, drift) before they hit the Khmer data. |
| macro-F1 + ROC-AUC on LIAR2 | Fake is the majority class there, so F1(fake) rewards "always fake" (0.73). |
| Official train/valid/test splits on LIAR2 | Comparable with published work. Tuning on validation only. |
| Bootstrap 95% CIs | Shows whether model differences are real or noise (they overlap). |
| Audit every column before using it | The LIAR2 history columns contain the answer (AUC 0.78 → 0.91). |
| FastAPI + React instead of a notebook-style UI | A real product boundary: the model is a service with a typed contract, the UI is replaceable, and the API can serve a bot or browser extension later. |
| Explanations sent as per-word impacts | The UI can highlight words in place (red towards fake, green towards real) instead of showing a separate list only. |
| Everything in `config.yaml` | Reproducible experiments: change one value and log it. |

## Testing

`tests/` has 30 pytest tests, including FastAPI endpoint tests with input validation and path-traversal checks,: text cleaning, features, claim matching, image hashing and ELA, an end-to-end build→train→predict run on a temporary project, the benchmark helpers and an end-to-end benchmark run on synthetic LIAR2-shaped data, and the CLI. GitHub Actions runs `ruff check` and `pytest` on Python 3.10 and 3.12, and type-checks and builds the web app, on every push.
