"""Real news examples (label 0) from the KhmerTimes-Summary dataset (MIT).

Only the opening sentences are kept so a "real" example has roughly the same
length as a social-media post; otherwise a model learns "long text = real".
"""
from __future__ import annotations

import logging

import pandas as pd
import requests

from ..config import Config

log = logging.getLogger(__name__)
ZW = "​‌‍﻿"


def download(cfg: Config) -> pd.DataFrame:
    raw = cfg.path("raw_dir") / cfg["real_news"]["raw_file"]
    if not raw.exists():
        log.info("Downloading KhmerTimes-Summary (~86 MB, once)...")
        r = requests.get(cfg["real_news"]["url"], timeout=600)
        r.raise_for_status()
        raw.write_bytes(r.content)
    return pd.read_csv(raw)


def lead(article: str, n_sentences: int = 2, max_chars: int = 350) -> str:
    """First n Khmer sentences (the Khmer full stop is '។')."""
    text = str(article).translate({ord(c): None for c in ZW}).strip()
    sentences = [s for s in text.split("។") if s.strip()]
    out = "។".join(sentences[:n_sentences]) + "។" if sentences else text
    return out[:max_chars]


def build_real_news(cfg: Config, n: int | None = None) -> pd.DataFrame:
    rc = cfg["real_news"]
    df = download(cfg).dropna(subset=["Article"])
    n = min(n or rc["n_samples"], len(df))
    df = df.sample(n=n, random_state=cfg["seed"])
    out = pd.DataFrame({
        "text": df["Article"].map(lambda a: lead(a, rc["lead_sentences"], rc["max_chars"])),
        "label": 0,
        "category": "news",
        "source": "khmertimes",
    })
    out = out[out["text"].str.len() > 40].reset_index(drop=True)
    out.to_csv(cfg.path("real_news"), index=False)
    log.info("Saved %d real news examples -> %s", len(out), cfg.path("real_news"))
    return out
