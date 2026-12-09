# Development Log

Write a short entry every working day: **what I did, what I found, what's next.**
Record numbers and config changes so any result can be reproduced.

Template:
```
## YYYY-MM-DD
**Did:**
**Found:**
**Problems / fixes:**
**Next:**
```

---

## 2026-12-09: v0.4.0 web app (Sachak) + REST API
**Did:** Replaced the Streamlit demo with a FastAPI backend and a React + TypeScript + Tailwind frontend using Lucide icons (the icon set used by shadcn/ui). Predictions now return a signed impact for every word, so the UI highlights words in place. Added a performance dashboard driven by the benchmark JSON, image forensics with a compare slider, dark mode and a mobile layout. 6 API tests, a CI web job, multi-stage Docker.

**Found:** Serving the model behind an API made the contracts explicit (input limits, error codes, missing-model handling), and the UI no longer depends on Python. The full app bundle is ~90 kB gzipped without a chart library.

**Next:** deploy the Docker image to Hugging Face Spaces and link it at the top of the README.

## 2026-12-09: v0.3.0 LIAR2 benchmark (real results)
**Why:** no labelled Khmer fake-news dataset exists (checked Hugging Face: no Khmer fake-news, spam or clickbait sets), so I added a public benchmark with real fact-checker labels to get honest results now.

**Did:** `kfn benchmark` on LIAR2 (official splits). Majority and bag-of-words baselines, NB / LR / SVM with a small hyperparameter search on validation, threshold on validation, bootstrap CIs, leakage, context and drift experiments. English model in the app. Notebook 05. 24 tests.

**Found:**
- Best (selected on validation): Linear SVM C=0.1, test macro-F1 **0.695** (95% CI 0.676–0.713), ROC-AUC **0.776**. Majority baseline 0.366. The three models' CIs overlap, so features matter more than the algorithm.
- **Leakage:** the speaker-history columns include the current claim's own rating in 100% of rows. With them AUC is 0.908; with the current claim removed it's 0.805. Never trust a big jump before auditing the columns.
- **Selection bias:** 93% of checked Facebook posts are false, so accuracy there is mostly the base rate.
- **Drift:** fake share went from 52% (≤2020) to 86% (2022–23). A model trained ≤2020 shows higher accuracy on 2022–23 only because of the base rate.
- Top "fake" words include politicians' names and topics, which is topic and selection bias, not evidence about anyone.
- LR with C=4 gave over-confident 100% scores; tuning C on validation fixed it (C=1 for LR, C=0.1 for SVM).

**Next:** try XLM-RoBERTa on LIAR2 in Colab (notebook 04); keep labelling Khmer posts.

## 2026-12-09: v0.2.0 project structure
**Did:** Turned the prototype into a package (`khmer_fakenews`) with the `kfn` CLI, a central config, 19 pytest tests (24 in v0.3.0), GitHub Actions CI, a Streamlit app (text, photo and report tabs), 4 notebooks and documentation.

**Found (demo data, not real results):**
- 81% of a 500-article Khmer Times sample contains zero-width spaces, which is a leakage risk, so they are now stripped.
- On synthetic demo posts all models score F1 ≈ 0.9–1.0. This is expected and **meaningless**, because made-up posts are too easy to separate.
- The demo model's top "real" feature is the Khmer full stop `។`, which is a style shortcut. Watch for this with real Facebook posts.
- pHash matched a known image after resizing to 50%, JPEG quality 30, grayscale and a 10% crop (distance ≤ 2/64). It failed after a 5° rotation (16) and mirroring (32).

**Next:** Phase 1 (publish on GitHub), then Phase 2: collect fact-checks and start labelling, 10–15 posts a day.

## 2026-12-08: v0.1.0 prototype
**Did:** First working scripts: real news download, demo seed, TF-IDF models, claim matcher, pHash and ELA, simple app.
