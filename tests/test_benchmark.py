"""LIAR2 benchmark: helpers + a fast end-to-end run on a tiny synthetic stand-in."""
import json

import numpy as np
import pandas as pd

from khmer_fakenews.benchmark import liar2
from khmer_fakenews.benchmark.run import bootstrap_ci, run
from khmer_fakenews.modeling.predict import Predictor

FAKE_WORDS = ["hoax", "secret", "banned", "shocking", "cure", "rigged"]
REAL_WORDS = ["budget", "percent", "report", "council", "increase", "voted"]


def fake_liar2(n: int, seed: int) -> pd.DataFrame:
    """Rows shaped like LIAR2, with words that weakly separate the classes."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        label = int(rng.integers(0, 6))
        words = FAKE_WORDS if label <= 2 else REAL_WORDS
        noise = rng.choice(FAKE_WORDS + REAL_WORDS, 3).tolist()
        text = " ".join(rng.choice(words, 4).tolist() + noise)
        hist = rng.integers(0, 4, 6)
        hist[label] += 1  # like real LIAR2: history includes the current claim
        rows.append({"id": i, "label": label, "statement": text,
                     "date": f"May 1, {2012 + i % 12}", "speaker": f"s{i % 30}",
                     "context": ["a Facebook post", "a tweet"][i % 2],
                     **dict(zip(liar2.HISTORY_COLS, hist.tolist()))})
    return pd.DataFrame(rows)


def test_prep_en_keeps_signals():
    assert liar2.prep_en("Shocking!!! 100% CURE, $5") == "shocking ! ! ! 100 % cure $ 5"


def test_prepare_binary_mapping(tmp_project):
    d = liar2.prepare(fake_liar2(60, 0), tmp_project)
    assert set(d["y"]) == {0, 1}
    assert (d.loc[d["label"] <= 2, "y"] == 1).all() and (d.loc[d["label"] >= 3, "y"] == 0).all()
    assert d["rating"].isin(liar2.RATINGS).all()


def test_history_leak_detected_and_corrected():
    d = fake_liar2(50, 1)
    assert liar2.history_leak_rate(d) == 1.0
    raw = liar2.history_features(d, corrected=False)
    fixed = liar2.history_features(d, corrected=True)
    assert raw.shape == fixed.shape == (50, 7)
    assert not np.allclose(raw, fixed)


def test_bootstrap_ci_is_ordered():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.6 + rng.random(300) * 0.4, 0, 1)
    ci = bootstrap_ci(y, p, 0.5, n=200)
    assert ci["macro_f1"][0] <= ci["macro_f1"][1] and ci["roc_auc"][0] <= ci["roc_auc"][1]


def test_end_to_end_benchmark(tmp_project, monkeypatch):
    cfg = tmp_project
    cfg["benchmark"]["min_context_rows"] = 5
    cfg["benchmark"]["grid"] = {k: {next(iter(v)): [next(iter(v.values()))[1]]}
                                for k, v in cfg["benchmark"]["grid"].items()}
    splits = {"train": fake_liar2(400, 2), "valid": fake_liar2(120, 3), "test": fake_liar2(120, 4)}
    monkeypatch.setattr(liar2, "download", lambda c: splits)
    m = run(cfg)
    assert m["selected_model"] in {"Naive Bayes", "Logistic Regression", "Linear SVM"}
    best = next(r for r in m["comparison"] if r["model"] == m["selected_model"])
    assert best["test"]["macro_f1"] > m["comparison"][0]["test"]["macro_f1"]  # beats majority
    assert m["leakage"]["own_rating_in_history_rate"] == 1.0
    saved = json.loads((cfg.path("reports_dir") / "benchmark" / "metrics.json").read_text())
    assert saved["dataset"] == "LIAR2"
    p = Predictor(cfg, model="liar2").predict("shocking secret cure hoax")
    assert p.probability > 0.5
