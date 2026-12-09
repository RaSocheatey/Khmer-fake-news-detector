"""LIAR2 loader: ~23k claims rated by PolitiFact fact-checkers (Apache-2.0).

Dataset: https://huggingface.co/datasets/chengxuphd/liar2
Paper:   Xu & Kechadi (2024), "An Enhanced Fake News Detection System With
         Fuzzy Deep Learning", IEEE Access 12. doi:10.1109/ACCESS.2024.3418340

Why it is in a Khmer project: there is no labelled Khmer fake-news dataset
yet. LIAR2 lets us test the SAME pipeline (TF-IDF + style features + model
comparison + threshold tuning) on real fact-checker labels today, and it
shows the pitfalls (leakage, selection bias, drift) we must avoid in Khmer.

Labels 0..5 = pants-on-fire, false, barely-true, half-true, mostly-true, true.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
import requests

from ..config import Config

log = logging.getLogger(__name__)

SPLITS = {"train": "train.csv", "valid": "valid.csv", "test": "test.csv"}
RATINGS = ["pants-on-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
HISTORY_COLS = ["pants_on_fire_counts", "false_counts", "mostly_false_counts",
                "half_true_counts", "mostly_true_counts", "true_counts"]
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?$%]")


def prep_en(text: object) -> str:
    """English preprocessing: lowercase, keep words, numbers and ! ? $ %."""
    return " ".join(_TOKEN.findall(str(text).lower()))


def download(cfg: Config) -> dict[str, pd.DataFrame]:
    bc = cfg["benchmark"]
    folder = cfg.root / bc["raw_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for split, fname in SPLITS.items():
        path = folder / fname
        if not path.exists():
            log.info("Downloading LIAR2 %s...", split)
            r = requests.get(f"{bc['base_url']}/{fname}", timeout=300)
            r.raise_for_status()
            path.write_bytes(r.content)
        out[split] = pd.read_csv(path)
    return out


def prepare(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Add binary target `y` (1 = fake), year, rating name and preprocessed text."""
    bc = cfg["benchmark"]
    d = df.copy()
    d = d[d["label"].isin(bc["fake_labels"] + bc["real_labels"])]
    d["y"] = d["label"].isin(bc["fake_labels"]).astype(int)
    d["rating"] = d["label"].map(dict(enumerate(RATINGS)))
    d["year"] = pd.to_numeric(d["date"].astype(str).str[-4:], errors="coerce")
    d["text"] = d["statement"].astype(str)
    d["prepped"] = d["text"].map(prep_en)
    return d.reset_index(drop=True)


def load(cfg: Config) -> dict[str, pd.DataFrame]:
    return {k: prepare(v, cfg) for k, v in download(cfg).items()}


def history_leak_rate(df: pd.DataFrame) -> float:
    """Share of rows whose speaker-history count for the row's OWN rating is >= 1.
    1.0 means the history columns always include the current statement -> leakage."""
    own = df[HISTORY_COLS].to_numpy()[np.arange(len(df)), df["label"].to_numpy()]
    return float((own >= 1).mean())


def history_features(df: pd.DataFrame, corrected: bool) -> np.ndarray:
    """Speaker credit history as proportions + log(total).
    corrected=True removes the current statement from its own rating count,
    so the feature only describes the speaker's OTHER statements."""
    h = df[HISTORY_COLS].to_numpy(dtype=float).copy()
    if corrected:
        h[np.arange(len(df)), df["label"].to_numpy()] -= 1
        h = np.clip(h, 0, None)
    total = h.sum(axis=1, keepdims=True)
    return np.hstack([h / np.maximum(total, 1), np.log1p(total)])
