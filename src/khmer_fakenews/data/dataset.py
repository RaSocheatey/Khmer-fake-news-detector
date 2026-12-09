"""Merge, balance and segment all sources into one training table.

Inputs                                          label
  data/processed/real_news.csv  (KhmerTimes)      0
  data/labeled/my_labeled_posts.csv  (yours)      0 / 1
  data/demo/demo_fake_seed.csv  (synthetic)       1   only if < min_real_fakes

Output: data/processed/dataset.csv
  text, label, category, source, segmented, is_demo
"""
from __future__ import annotations

import logging

import pandas as pd

from ..config import Config
from ..text import segment

log = logging.getLogger(__name__)
COLUMNS = ["text", "label", "category", "source"]


def _read(path, default_source: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path).dropna(subset=["text", "label"])
    df = df[df["text"].astype(str).str.strip() != ""].copy()
    df["label"] = df["label"].astype(int)
    for col, default in (("category", "unknown"), ("source", default_source)):
        df[col] = df[col].fillna(default) if col in df else default
    return df[COLUMNS]


def build_dataset(cfg: Config) -> pd.DataFrame:
    dc = cfg["dataset"]
    real_news = _read(cfg.path("real_news"), "khmertimes")
    if real_news.empty:
        raise FileNotFoundError("No real news yet. Run: kfn get-news")
    mine = _read(cfg.path("labeled"), "my_labeled")
    n_real_fakes = int((mine["label"] == 1).sum())

    parts = [real_news.assign(is_demo=False), mine.assign(is_demo=False)]
    using_demo = n_real_fakes < dc["min_real_fakes"]
    if using_demo:
        log.warning("Only %d real fake posts (need %d+). Adding SYNTHETIC demo posts so "
                    "the pipeline runs. Metrics are NOT meaningful.",
                    n_real_fakes, dc["min_real_fakes"])
        demo = _read(cfg.path("demo_seed"), "synthetic_demo")
        parts.append(demo.assign(is_demo=True))

    df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    df["text"] = df["text"].astype(str).str.strip()
    df = df.drop_duplicates(subset="text")

    # balance: keep every hand-labelled row, sample news to <= real_per_fake per fake
    fakes = df[df["label"] == 1]
    own_real = df[(df["label"] == 0) & (df["source"] != "khmertimes")]
    news = df[(df["label"] == 0) & (df["source"] == "khmertimes")]
    n_news = max(0, min(len(news), dc["real_per_fake"] * len(fakes) - len(own_real)))
    news = news.sample(n=n_news, random_state=cfg["seed"])
    df = pd.concat([fakes, own_real, news], ignore_index=True)
    df = df.sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True)

    log.info("Segmenting %d texts...", len(df))
    df["segmented"] = df["text"].map(segment)
    df.to_csv(cfg.path("dataset"), index=False)
    log.info("Saved %s\n%s", cfg.path("dataset"),
             df.groupby(["label", "source"]).size().rename("rows").to_string())
    return df
