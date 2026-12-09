# Data Card

This project uses two datasets: **LIAR2** (public benchmark, real labels, used now) and the **Khmer dataset** (being built).

## A. LIAR2 benchmark (English)
| | |
|---|---|
| Source | [chengxuphd/liar2](https://huggingface.co/datasets/chengxuphd/liar2), Xu & Kechadi (2024), IEEE Access |
| Licence | Apache-2.0 (downloaded by `kfn benchmark`, not committed) |
| Size | 22,962 claims: train 18,369 · validation 2,297 · test 2,296 (official splits) |
| Labels | 6 PolitiFact ratings → binary: pants-on-fire, false, barely-true = fake (57.7%); half-true, mostly-true, true = real |
| Fields used | `statement` (text). `context`, `date` for analysis only |
| **Not used** | Speaker credit-history counts: they include the current claim's own rating in 100% of rows (**leakage**, see README) |
| Known biases | US politics, English. Claims are *selected* by fact-checkers (93% of checked Facebook posts are false). Fake share rises from 52% (≤2020) to 86% (2022–23) |

## B. Khmer dataset

_Fill in the blanks (`___`) once the labelled Khmer dataset is complete._

## Summary
| | |
|---|---|
| Task | Binary classification: misleading (1) vs real (0) Khmer social-media posts |
| Language | Khmer (km), some English words and numbers |
| Size | ___ posts (___ fake / ___ real) |
| Collection period | ___ to ___ |
| Annotator agreement | ___% on 30 double-labelled rows |

## Sources

| Source | Label | Rows | Licence / terms | How collected |
|---|---|---|---|---|
| [KhmerTimes-Summary](https://huggingface.co/datasets/Zedthecodex/KhmerTimes-Summary) (Khmer Times articles) | 0 | ___ | MIT | `kfn get-news`; first 2 sentences, ≤350 chars |
| Facebook pages of established news outlets (≥5) | 0 | ___ | Public posts; research use | Manual copy, link kept |
| Posts debunked by [Fact Crescendo Cambodia](https://cambodia.factcrescendo.com) | 1 | ___ | Credited, research use | Manual, evidence link kept |
| `data/demo/demo_fake_seed.csv` | 1 | 40 | MIT (this project) | **Synthetic**, written for testing. Used only while real fakes < 30 |

## Preprocessing
1. Remove zero-width characters (U+200B etc.), because they are present in 81% of a 500-article news sample and absent from most posts (a leakage risk).
2. Convert Khmer digits to 0–9 and replace URLs with the `URL` token.
3. Segment words with `khmer-nltk`, which produces the `segmented` column.
4. Remove duplicate texts, then balance to at most 3 real posts per fake post.

## Fields (`data/processed/dataset.csv`)
`text`, `label`, `category`, `source`, `segmented`, `is_demo`

## Known biases and risks
- **Source/style bias:** real news is formally written, while posts are informal. A model can learn style instead of truth. This is measured by the per-source accuracy table.
- **Topic bias:** fact-checkers focus on viral topics, so some kinds of misinformation are missing.
- **Time:** the topics belong to the collection period, so performance can drop on new topics.
- **Label noise:** depends on fact-check coverage. Unverified claims are excluded.
- **Sensitive content:** some posts are about politics or real people. Personal data (phones, private names) is removed.

## Intended use
Research and education on low-resource misinformation detection, and as a **support tool for human reviewers**. Not for automatic moderation or for judging people.
