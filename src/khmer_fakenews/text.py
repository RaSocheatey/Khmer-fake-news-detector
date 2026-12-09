"""Khmer text cleaning and word segmentation.

Khmer is written without spaces between words, so text must be *segmented*
before we can count words. We use khmer-nltk (a CRF segmenter).

We also strip zero-width spaces (U+200B). News websites insert them between
words but Facebook posts rarely do; leaving them in would let a model learn
"invisible spaces = real news" -- a classic case of **data leakage**.
"""
from __future__ import annotations

import logging
import re
import warnings
from functools import lru_cache

ZERO_WIDTH = re.compile(r"[​‌‍﻿]")
URL = re.compile(r"https?://\S+|www\.\S+")
SPACES = re.compile(r"\s+")
KHMER_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")


def clean(text: object) -> str:
    """Remove invisible characters and links, normalise digits and spaces."""
    t = "" if text is None else str(text)
    t = ZERO_WIDTH.sub("", t)
    t = URL.sub(" URL ", t)
    t = t.translate(KHMER_DIGITS)
    return SPACES.sub(" ", t).strip()


@lru_cache(maxsize=1)
def _tokenizer():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from khmernltk import word_tokenize
    # khmer-nltk sets its own DEBUG logger on import; keep the console quiet
    nltk_log = logging.getLogger("khmer-nltk")
    nltk_log.setLevel(logging.WARNING)
    nltk_log.propagate = False
    return word_tokenize


def tokenize(text: object) -> list[str]:
    """Clean text and split it into Khmer words (whitespace tokens dropped)."""
    t = clean(text)
    if not t:
        return []
    return [w.strip() for w in _tokenizer()(t, return_tokens=True) if w.strip()]


def segment(text: object) -> str:
    """Words joined by single spaces: 'ផឹក ទឹក ក្តៅ'. Ready for TF-IDF."""
    return " ".join(tokenize(text))
