"""Hand-crafted *style* features: the interpretable data-mining part.

Beyond *which* words appear (TF-IDF), misleading posts share a recognisable
style: urgency, requests to share, promises of money, 100% certainty,
"they are hiding this", and calls to click links or send codes.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

SIGNALS: dict[str, list[str]] = {
    "urgency":   ["បន្ទាន់", "ប្រញាប់", "ឥឡូវនេះ", "ភ្លាម", "មុនគេលុប", "យឺតពេល"],
    "share_ask": ["ចែករំលែក", "ប្រាប់គ្នា", "តាក់", "share"],
    "money":     ["ដុល្លារ", "លុយ", "រង្វាន់", "កាដូ", "$", "ចំណេញ", "ឥតគិតថ្លៃ"],
    "certainty": ["100%", "100ភាគរយ", "ធានា", "មិនគួរឲ្យជឿ", "ភ្ញាក់ផ្អើល"],
    "secrecy":   ["លាក់", "មិនចង់ឲ្យអ្នកដឹង", "គ្មានអ្នកណាហ៊ាន", "អាថ៌កំបាំង"],
    "action":    ["ចុច", "លីង", "URL", "ឆាត", "Telegram", "OTP", "លេខសម្ងាត់", "បង់ថ្លៃ"],
}
FEATURE_NAMES: list[str] = [*SIGNALS, "exclamations", "numbers", "length_words"]


def split_words(s: str) -> list[str]:
    """Tokenizer for already-segmented text (module-level so models pickle)."""
    return s.split()


def style_vector(text: str) -> list[float]:
    """Raw counts for each signal in FEATURE_NAMES."""
    t = str(text)
    joined = t.replace(" ", "")  # segmented text has spaces between words
    row: list[float] = [
        sum(joined.count(k.replace(" ", "")) for k in kws) for kws in SIGNALS.values()
    ]
    row.append(t.count("!") + t.count("！"))
    row.append(len(re.findall(r"\d+", t)))
    row.append(len(t.split()))
    return row


def signals_found(text: str) -> dict[str, int]:
    """Non-zero warning signals (used by the app to explain a score)."""
    vec = style_vector(text)
    return {n: int(v) for n, v in zip(FEATURE_NAMES[:-2], vec) if v > 0}


class StyleFeatures(BaseEstimator, TransformerMixin):
    """scikit-learn transformer: text -> log(1 + counts)."""

    def fit(self, X, y=None):  # noqa: N803 (sklearn naming)
        return self

    def transform(self, X):  # noqa: N803
        return np.log1p(np.array([style_vector(x) for x in X], dtype=float))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"style:{n}" for n in FEATURE_NAMES])
