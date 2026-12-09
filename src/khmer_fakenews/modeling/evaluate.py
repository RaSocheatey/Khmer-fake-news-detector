"""Metrics, threshold selection and report figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

BLUE, GREY, RED = "#2a6fdb", "#b8c7e0", "#d9534f"


def scores(y_true, proba, threshold: float) -> dict[str, float]:
    pred = (np.asarray(proba) >= threshold).astype(int)
    out = {
        "f1": f1_score(y_true, pred, zero_division=0),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "accuracy": float((pred == np.asarray(y_true)).mean()),
    }
    if len(set(y_true)) > 1:
        out["roc_auc"] = roc_auc_score(y_true, proba)
        out["pr_auc"] = average_precision_score(y_true, proba)
    return {k: round(float(v), 4) for k, v in out.items()}


def best_threshold(y_true, proba, average: str = "binary") -> float:
    """Threshold that maximises F1 on held-out predictions (out-of-fold or a
    validation set, never the test set). average="macro" balances both classes."""
    grid = np.arange(0.2, 0.81, 0.02)
    f1s = [f1_score(y_true, (np.asarray(proba) >= t).astype(int), average=average,
                    zero_division=0) for t in grid]
    return round(float(grid[int(np.argmax(f1s))]), 2)


def per_source(df_test: pd.DataFrame, proba, threshold: float) -> pd.DataFrame:
    """Accuracy per data source: reveals if the model only learned a source's style."""
    d = df_test.assign(pred=(np.asarray(proba) >= threshold).astype(int))
    g = d.groupby("source").apply(
        lambda x: pd.Series({"rows": len(x),
                             "accuracy": round((x["pred"] == x["label"]).mean(), 3)}),
        include_groups=False)
    return g.reset_index()


def plot_model_comparison(cv: pd.DataFrame, best: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(cv["model"], cv["f1_mean"], xerr=cv["f1_std"],
            color=[BLUE if m == best else GREY for m in cv["model"]])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 (fake class), mean ± std over CV folds")
    ax.set_title("Model comparison (cross-validation)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(y_true, pred, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, pred, display_labels=["real", "fake"],
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_pr_curve(y_true, proba, threshold: float, path: Path) -> None:
    prec, rec, thr = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.plot(rec, prec, color=BLUE, label=f"AP = {average_precision_score(y_true, proba):.2f}")
    idx = int(np.argmin(np.abs(thr - threshold))) if len(thr) else 0
    ax.scatter(rec[idx], prec[idx], color=RED, zorder=3, label=f"threshold {threshold}")
    ax.set_xlabel("Recall (share of fakes caught)")
    ax.set_ylabel("Precision (share of flags that are right)")
    ax.set_ylim(0, 1.05); ax.grid(alpha=.3); ax.legend(loc="lower left")
    ax.set_title("Precision–recall (test set)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_style_signals(style: pd.DataFrame, path: Path) -> None:
    means = style.groupby("label").mean().T
    means = means[[c for c in ["real", "fake"] if c in means.columns]]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    means.plot.bar(ax=ax, color=[GREY, RED][: len(means.columns)])
    ax.set_ylabel("average count per post"); ax.set_title("Style signals: real vs fake")
    plt.xticks(rotation=30, ha="right"); fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)


def plot_length(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for lab, color, name in ((0, GREY, "real"), (1, RED, "fake")):
        n = df.loc[df["label"] == lab, "segmented"].str.split().str.len()
        ax.hist(n, bins=30, alpha=.7, color=color, label=name)
    ax.set_xlabel("words per post"); ax.set_ylabel("posts"); ax.legend()
    ax.set_title("Post length distribution")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
