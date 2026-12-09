# Data folder

| Folder | Content | In git? |
|---|---|---|
| `raw/` | Downloaded source files (KhmerTimes CSV ~86 MB; `liar2/` benchmark CSVs ~24 MB) | No: re-download with `kfn get-news` / `kfn benchmark` |
| `processed/` | `real_news.csv`, `dataset.csv` | No: rebuild with `kfn build-dataset` |
| `external/` | `factchecks.csv` from Fact Crescendo Cambodia | No: re-collect with `kfn collect-factchecks` |
| `labeled/` | **Your** `my_labeled_posts.csv` | Your choice (see `.gitignore`) |
| `templates/` | Empty labelling template | Yes |
| `demo/` | 40 **synthetic** demo posts (see its README) | Yes |
| `known_fake_images/` | Photos proven fake/misused, for pHash matching | Yes (demo image) |

See [docs/DATA_CARD.md](../docs/DATA_CARD.md) for sources, licences and known biases.
