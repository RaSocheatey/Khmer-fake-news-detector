"""Train, compare and evaluate text classifiers.

Protocol (standard ML practice, worth explaining in interviews):
  1. Hold out a stratified test set (20%) and do not touch it until the end.
  2. Compare candidate models with stratified k-fold cross-validation on the
     training part only (metric: F1 of the fake class).
  3. Pick the decision threshold from out-of-fold predictions (still no test).
  4. Refit the best model on all training data and evaluate ONCE on the test set.
  5. Save model + metadata, metrics.json, figures and a markdown report.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)

from .. import __version__
from ..config import Config
from ..features import FEATURE_NAMES, style_vector
from . import evaluate as ev
from .pipelines import DISPLAY_NAMES, build_pipeline, feature_weights

log = logging.getLogger(__name__)
MODEL_FILE = "text_model.joblib"


def train(cfg: Config) -> dict:
    tc, seed = cfg["training"], cfg["seed"]
    reports = cfg.path("reports_dir")
    figs = reports / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cfg.path("dataset")).dropna(subset=["segmented"])
    df["segmented"] = df["segmented"].astype(str)
    demo = bool(df.get("is_demo", pd.Series(False)).any())
    train_df, test_df = train_test_split(df, test_size=tc["test_size"], stratify=df["label"],
                                         random_state=seed)
    X, y = train_df["segmented"], train_df["label"].to_numpy()
    n_splits = int(min(tc["cv_folds"], np.bincount(y).min()))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # 2. compare models
    rows = []
    for name in tc["models"]:
        res = cross_validate(build_pipeline(name, cfg["features"], seed), X, y, cv=cv,
                             scoring=["f1", "precision", "recall"], n_jobs=1)
        rows.append({"model": DISPLAY_NAMES[name], "key": name,
                     "f1_mean": res["test_f1"].mean(), "f1_std": res["test_f1"].std(),
                     "precision": res["test_precision"].mean(),
                     "recall": res["test_recall"].mean()})
        log.info("%-20s F1 %.3f ± %.3f", DISPLAY_NAMES[name],
                 rows[-1]["f1_mean"], rows[-1]["f1_std"])
    cv_table = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
    best_key = cv_table.iloc[0]["key"]
    best_name = DISPLAY_NAMES[best_key]

    # 3. threshold from out-of-fold probabilities
    oof = cross_val_predict(build_pipeline(best_key, cfg["features"], seed), X, y, cv=cv,
                            method="predict_proba")[:, 1]
    threshold = ev.best_threshold(y, oof)

    # 4. refit + single test evaluation
    model = build_pipeline(best_key, cfg["features"], seed).fit(X, y)
    proba = model.predict_proba(test_df["segmented"])[:, 1]
    pred = (proba >= threshold).astype(int)
    test_scores = ev.scores(test_df["label"], proba, threshold)
    by_source = ev.per_source(test_df, proba, threshold)
    log.info("Best: %s | threshold %.2f | test %s", best_name, threshold, test_scores)

    # explanations
    top_fake, top_real = [], []
    fw = feature_weights(model)
    if fw is not None:
        names, w = fw
        keep = [i for i, n in enumerate(names) if n.startswith(("words__", "style__"))]
        order = sorted(keep, key=lambda i: w[i])
        top_fake = [names[i].split("__", 1)[1] for i in order[::-1][:20]]
        top_real = [names[i].split("__", 1)[1] for i in order[:20]]

    # figures
    ev.plot_model_comparison(cv_table.iloc[::-1], best_name, figs / "model_comparison.png")
    ev.plot_confusion(test_df["label"], pred, f"Confusion matrix – {best_name}",
                      figs / "confusion_matrix.png")
    ev.plot_pr_curve(test_df["label"].to_numpy(), proba, threshold, figs / "precision_recall.png")
    style = pd.DataFrame([style_vector(t) for t in df["segmented"]], columns=FEATURE_NAMES)
    style = style.drop(columns=["length_words"])
    style["label"] = df["label"].map({0: "real", 1: "fake"}).to_numpy()
    ev.plot_style_signals(style, figs / "style_signals.png")
    ev.plot_length(df, figs / "length_distribution.png")

    mistakes = test_df.assign(p_fake=proba.round(3), predicted=pred)
    mistakes = mistakes[mistakes["predicted"] != mistakes["label"]]
    mistakes[["text", "label", "predicted", "p_fake", "source"]].to_csv(
        reports / "test_mistakes.csv", index=False)

    trained_at = datetime.now().isoformat(timespec="seconds")
    metrics = {
        "trained_at": trained_at, "version": __version__, "demo_data": demo,
        "rows": {"total": len(df), "fake": int(df["label"].sum()),
                 "real": int((df["label"] == 0).sum()), "test": len(test_df)},
        "best_model": best_name, "threshold": threshold, "cv_folds": n_splits,
        "cv": cv_table.drop(columns="key").round(4).to_dict(orient="records"),
        "test": test_scores, "test_by_source": by_source.to_dict(orient="records"),
        "top_fake_features": top_fake, "top_real_features": top_real,
    }
    (reports / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    _write_report(reports / "text_model_report.md", metrics, cv_table, by_source, len(mistakes))

    artifact = {"pipeline": model, "threshold": threshold, "model_name": best_name,
                "trained_at": trained_at, "demo_data": demo, "metrics": test_scores,
                "version": __version__}
    joblib.dump(artifact, cfg.path("models_dir") / MODEL_FILE)
    log.info("Saved model -> %s", cfg.path("models_dir") / MODEL_FILE)
    return metrics


def _write_report(path, m, cv_table, by_source, n_mistakes) -> None:
    warn = ("> ⚠️ **Demo data.** This run includes synthetic demo posts. The numbers prove "
            "the pipeline works; they are **not** real-world performance.\n\n"
            if m["demo_data"] else "")
    t = m["test"]
    lines = [
        f"# Text model report\n\n_Trained {m['trained_at']} · v{m['version']}_\n\n{warn}",
        f"**Data:** {m['rows']['total']} posts ({m['rows']['fake']} fake / "
        f"{m['rows']['real']} real), test set {m['rows']['test']}.\n",
        f"## 1. Cross-validation ({m['cv_folds']}-fold, training set only)\n",
        "| Model | F1 | ± | Precision | Recall |", "|---|---|---|---|---|",
        *[f"| {r.model}{' ✅' if i == 0 else ''} | {r.f1_mean:.3f} | {r.f1_std:.3f} | "
          f"{r.precision:.3f} | {r.recall:.3f} |" for i, r in enumerate(cv_table.itertuples())],
        f"\n## 2. Held-out test: {m['best_model']} (threshold {m['threshold']})\n",
        "| F1 | Precision | Recall | Accuracy | ROC-AUC | PR-AUC |", "|---|---|---|---|---|---|",
        f"| {t['f1']:.3f} | {t['precision']:.3f} | {t['recall']:.3f} | {t['accuracy']:.3f} | "
        f"{t.get('roc_auc', float('nan')):.3f} | {t.get('pr_auc', float('nan')):.3f} |",
        "\n## 3. Accuracy by source (bias check)\n",
        "If one source is much worse, the model may be learning *who wrote it*, "
        "not *what it says*.\n",
        "| Source | Rows | Accuracy |", "|---|---|---|",
        *[f"| {r.source} | {int(r.rows)} | {r.accuracy:.3f} |" for r in by_source.itertuples()],
        "\n## 4. What the model learned\n",
        f"**Pushes towards FAKE:** {', '.join(m['top_fake_features']) or 'n/a'}\n",
        f"**Pushes towards REAL:** {', '.join(m['top_real_features']) or 'n/a'}\n",
        f"\n## 5. Error analysis\n\n{n_mistakes} test mistakes saved to "
        "`reports/test_mistakes.csv`. "
        "Read every one and write down *why* it failed in `docs/DEVLOG.md`.\n",
        "\n## Figures\n",
        "![model comparison](figures/model_comparison.png)",
        "![confusion matrix](figures/confusion_matrix.png)",
        "![precision recall](figures/precision_recall.png)",
        "![style signals](figures/style_signals.png)",
        "![length](figures/length_distribution.png)",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
