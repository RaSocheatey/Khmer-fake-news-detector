# Project Process: step-by-step notes

This is the working plan for the project, from first setup to a finished portfolio piece.
Tick the boxes as you go and record what happened in [DEVLOG.md](DEVLOG.md).

**Total time:** about 6 weeks at 1–2 hours a day. Most of the time goes into data, which is normal in real data-science work.

| Phase | What | Time | Output |
|---|---|---|---|
| 0 | Set up and run the demo | Day 1 | Working app on your laptop |
| 1 | Publish on GitHub | Day 1 | Public repo with green CI |
| 2 | Collect and label data | Weeks 1–3 | `my_labeled_posts.csv` (150+ fake, 300+ real) |
| 3 | Exploratory analysis | Week 3 | Notebook 01 with your findings |
| 4 | Modelling and error analysis | Week 4 | Real metrics, report, DEVLOG entries |
| 5 | Deep learning (optional) | Week 5 | XLM-R vs classic comparison |
| 6 | Image database | Parallel | Known fake images indexed |
| 7 | Polish and deploy | Week 6 | README results, model card, live demo |
| 8 | Share | Week 6 | LinkedIn post, CV line, interview prep |

---

## Phase 0: Set up and run the demo (Day 1)

**Install once:** [Python 3.10+](https://www.python.org/downloads/) (tick "Add to PATH" on Windows), [Node.js 20+](https://nodejs.org/) for the web app, [Git](https://git-scm.com/downloads) and [VS Code](https://code.visualstudio.com/).

```bash
cd khmer-fake-news-detector
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev,notebooks]"

kfn benchmark                        # ~2 min: LIAR2, real labels, real results
kfn demo                             # ~1 min: Khmer news + demo posts, train
pytest                               # should print: 30 passed
cd web && npm ci && npm run build && cd ..   # build the web app
kfn serve                            # open http://localhost:8000
```

- [ ] `kfn benchmark` finished. Read `reports/benchmark/report.md` and notebook 05
- [ ] `kfn demo` finished without errors
- [ ] `pytest` shows all tests passed
- [ ] The app opens. Try both models on the Analyze page, the example photos on Image forensics, and the Model performance dashboard
- [ ] Open http://localhost:8000/docs and try `POST /api/analyze` from the API reference
- [ ] Read `reports/text_model_report.md` and notice the **demo data** warning

**If something fails:** read the last line of the error, search it online, and write the problem and the fix in DEVLOG. Fixing setup problems is part of the job.

---

## Phase 1: Publish on GitHub (Day 1)

1. Create a **new empty** repository on GitHub named `khmer-fake-news-detector` (no README, no licence, because the project already has both).
2. Replace every `YOUR_GITHUB_USERNAME` and `YOUR_PROFILE` with your own names. In VS Code: **Ctrl+Shift+H** → search `YOUR_GITHUB_USERNAME` → replace all.
3. Push:

```bash
git init
git add .
git commit -m "feat: initial pipeline, CLI, app, tests and docs"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/khmer-fake-news-detector.git
git push -u origin main
```

4. Open the **Actions** tab on GitHub. The CI workflow should turn ✅ green within a few minutes.
5. On your GitHub profile, click **Customize your pins** and pin this repo.

- [ ] Repo is public and CI is green
- [ ] Placeholders replaced
- [ ] Repo pinned on profile

**Commit habit (from now on):** commit after every finished step with a clear message. Recruiters look at commit history.

```text
data: add 50 labelled posts (health myths, scams)
feat: add mirrored-image hashing
exp: try char n-grams 1-5 (F1 0.71 -> 0.74)
docs: fill model card with real results
fix: handle empty posts in build-dataset
```

---

## Phase 2: Collect and label data (Weeks 1–3) ⭐ the most important phase

**Goal:** 150+ fake/misleading posts and 300+ real posts, each with a source link. Read [LABELING_GUIDELINES.md](LABELING_GUIDELINES.md) first.

### 2.1 Get the fact-check list
```bash
kfn collect-factchecks --pages 10 --images
```
This saves `data/external/factchecks.csv` (title, verdict, link, image) and downloads fact-check images into `data/known_fake_images/`. Open the CSV in Excel and sort by `verdict`.

### 2.2 Label fake posts (label = 1)
For each fact-check with verdict **False / Misleading / Altered**:
1. Open the fact-check article and find the **original viral post** it describes (it is usually quoted or shown as a screenshot).
2. Copy the **Khmer text** of the post. If the post is only an image, type the Khmer text from the image.
3. Add a row to `data/labeled/my_labeled_posts.csv` (copy the header from `data/templates/my_labeled_posts_TEMPLATE.csv`):

| text | label | category | source | post_link | evidence_link | date_posted | notes |
|---|---|---|---|---|---|---|---|
| (Khmer text) | 1 | health | facebook | … | fact-check URL | 2026-11-20 | old photo reused |

Categories: `health`, `scam`, `job`, `disaster`, `politics`, `celebrity`, `other`.

### 2.3 Label real posts (label = 0)
Copy normal posts from the Facebook pages of **at least 5 different** established Khmer news outlets, and mix topics (health, economy, education, local news). Using many sources stops the model from learning one outlet's writing style.

### 2.4 Quality control
- [ ] Every label-1 row has an `evidence_link`
- [ ] No duplicates (same text twice)
- [ ] Ask a friend to label 30 random rows without seeing your labels, then count the disagreements and write the agreement % in DATA_CARD.md
- [ ] Commit progress every few days: `git commit -m "data: +40 labelled posts (total 160)"`

**Pace:** 10–15 posts a day. Write down where you found each batch in DEVLOG.

**Privacy:** remove phone numbers and the names of private individuals from post text. Don't commit screenshots of people's profiles.

---

## Phase 3: Exploratory analysis (Week 3)

```bash
kfn build-dataset
jupyter notebook notebooks/01_eda.ipynb
```

- [ ] Run all cells with your real data
- [ ] Fill in the **Findings** cell: class balance, length gap, strongest style signals, possible shortcuts
- [ ] Copy the 3 most interesting findings into DEVLOG

**Questions to answer:** Are fake posts shorter? Which signals differ most? Do some words appear only because of one source, such as an outlet's name? If so, add a cleaning rule.

---

## Phase 4: Modelling and error analysis (Week 4)

```bash
kfn train
kfn info
```
Open `reports/text_model_report.md` and `notebooks/02_modeling.ipynb`.

- [ ] Record CV and test results in DEVLOG
- [ ] **Bias check:** in the report's "accuracy by source" table, is one source much worse?
- [ ] **Error analysis:** read every row of `reports/test_mistakes.csv` and give each a reason (sarcasm? news about a scam? very short post?)
- [ ] Run **at least 3 experiments**, changing **one thing at a time** in `configs/config.yaml`:

| Experiment | Change in config | Result (CV F1) |
|---|---|---|
| Baseline | – | |
| Longer char n-grams | `char_ngram: [1, 5]` | |
| Words only (no bigrams) | `word_ngram: [1, 1]` | |
| More real per fake | `real_per_fake: 5` | |

- [ ] Choose the final model and explain the choice: precision vs recall, and which mistake costs more

---

## Phase 5: Deep learning, optional (Week 5)

Open `notebooks/04_xlmr_finetune_colab.ipynb` in Google Colab with a T4 GPU, upload your labelled CSV and run it. It uses the **same test split** as the classic models, so the comparison is fair.

- [ ] Add the XLM-R row to the README results table
- [ ] Write in DEVLOG: is the gain worth the cost (GPU, time, complexity)?

---

## Phase 6: Image database (parallel to phase 2)

- [ ] Save the **original viral image** of each fake post you label into `data/known_fake_images/` (name it `fc_<short-topic>.jpg`)
- [ ] Test: `kfn check-image <a re-posted copy>` should report a match
- [ ] Run `notebooks/03_image_forensics.ipynb` again and note the rotation/mirror limitation
- [ ] Optional improvement: also index mirrored copies (see the notebook's observation)

---

## Phase 7: Polish and deploy (Week 6)

- [ ] Replace the README's **Results: Khmer track** paragraph with your real Khmer table (the LIAR2 results are already there)
- [ ] Fill [MODEL_CARD.md](MODEL_CARD.md) and [DATA_CARD.md](DATA_CARD.md)
- [ ] Retake the app screenshots in `assets/` with the real model
- [ ] Re-run notebooks 01–03 so their outputs show real data: `make notebooks`
- [ ] Update CHANGELOG.md to `1.0.0`
- [ ] **Free live demo** with Docker on [Hugging Face Spaces](https://huggingface.co/spaces) (free CPU tier):
  1. Create a Space → SDK **Docker** → blank template
  2. Push this repo to the Space (or connect it to GitHub). The `Dockerfile` builds the web app, installs the API, downloads the data and trains both models
  3. The container listens on `$PORT`, so no changes are needed. Put the Space link at the top of the README
  - Alternatives: Render or Railway (both deploy straight from the `Dockerfile`)

---

## Phase 8: Share

- [ ] **CV line:**
  > **Khmer Fake News Detector** (Python, scikit-learn, Streamlit) · github.com/…
  > Built an NLP pipeline for Khmer misinformation (segmentation, TF-IDF, style features, NB/LR/SVM) with claim matching and photo forensics (pHash, ELA). Benchmarked on 23k fact-checked claims (LIAR2): macro-F1 0.695 vs 0.366 baseline; found label leakage in the dataset's history features (AUC 0.91 → 0.80 after correction). Streamlit app, 24 tests, CI.
- [ ] **LinkedIn post:** the problem (1 line), what you built (3 bullets), one surprising finding, a screenshot and the repo link
- [ ] Practise the interview answers in your private study guide out loud (kept out of this public repo on purpose)
