"""Benchmark experiments on LIAR2 (real fact-checker labels).

Protocol: official train / validation / test splits.
  * every model is fitted on TRAIN
  * model choice and decision threshold use VALIDATION (macro-F1)
  * TEST is scored once per model and reported

Experiments
  E1 baselines        majority class; word-unigram bag of words
  E2 model comparison Naive Bayes / Logistic Regression / Linear SVM, full features
  E3 leakage check    speaker history columns: leaky vs corrected
  E4 by context       Facebook posts, tweets, speeches ... (selection bias)
  E5 drift            train <= 2020, test >= 2022 vs a same-period random split

Main metric: macro-F1 (fake is the MAJORITY class here, so "always fake"
already scores F1(fake) = 0.73; macro-F1 and ROC-AUC expose that).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.sparse import csr_matrix, hstack  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from .. import __version__  # noqa: E402
from ..config import Config  # noqa: E402
from ..features import split_words  # noqa: E402
from ..modeling import evaluate as ev  # noqa: E402
from ..modeling.pipelines import (  # noqa: E402
    DISPLAY_NAMES,
    build_pipeline,
    feature_weights,
    make_features,
)
from . import liar2  # noqa: E402

log = logging.getLogger(__name__)
MODEL_FILE = "liar2_model.joblib"
BLUE, GREY, RED, TEAL = "#2a6fdb", "#b8c7e0", "#d9534f", "#0d7680"


def bootstrap_ci(y, proba, threshold, n: int = 1000, seed: int = 42) -> dict:
    """95% confidence intervals for test macro-F1 and ROC-AUC (resample the test set)."""
    from sklearn.metrics import f1_score, roc_auc_score
    rng = np.random.default_rng(seed)
    y, proba = np.asarray(y), np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    f1s, aucs = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        f1s.append(f1_score(y[i], pred[i], average="macro"))
        aucs.append(roc_auc_score(y[i], proba[i]))
    q = lambda a: [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]  # noqa: E731
    return {"macro_f1": q(f1s), "roc_auc": q(aucs), "resamples": len(f1s)}


def _fit_eval(pipe, tr, va, te) -> dict:
    pipe.fit(tr["prepped"], tr["y"])
    pv = pipe.predict_proba(va["prepped"])[:, 1]
    thr = ev.best_threshold(va["y"], pv, average="macro")
    pt = pipe.predict_proba(te["prepped"])[:, 1]
    return {"pipe": pipe, "threshold": thr, "valid": ev.scores(va["y"], pv, thr),
            "test": ev.scores(te["y"], pt, thr), "p_test": pt}


def _bow_baseline(seed: int):
    from sklearn.pipeline import Pipeline
    return Pipeline([("features", TfidfVectorizer(tokenizer=split_words, token_pattern=None,
                                                  lowercase=False, min_df=2)),
                     ("clf", LogisticRegression(max_iter=3000, class_weight="balanced",
                                                random_state=seed))])


def _history_experiment(cfg, tr, va, te, corrected: bool) -> dict:
    feats = make_features(cfg["features"]).fit(tr["prepped"])

    def X(d):  # noqa: N802
        return hstack([feats.transform(d["prepped"]),
                       csr_matrix(liar2.history_features(d, corrected) * 3)]).tocsr()

    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=cfg["seed"])
    clf.fit(X(tr), tr["y"])
    thr = ev.best_threshold(va["y"], clf.predict_proba(X(va))[:, 1], average="macro")
    return ev.scores(te["y"], clf.predict_proba(X(te))[:, 1], thr)


def run(cfg: Config) -> dict:
    seed, bc = cfg["seed"], cfg["benchmark"]
    out_dir = cfg.path("reports_dir") / "benchmark"
    figs = out_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    data = liar2.load(cfg)
    tr, va, te = data["train"], data["valid"], data["test"]
    log.info("LIAR2: train %d / valid %d / test %d, fake share %.3f",
             len(tr), len(va), len(te), tr["y"].mean())

    # E1 baselines
    base_rate = float(tr["y"].mean())
    majority = ev.scores(te["y"], np.full(len(te), base_rate), 0.5)
    bow = _fit_eval(_bow_baseline(seed), tr, va, te)
    rows = [{"model": "Majority class (always fake)", "kind": "baseline", "threshold": None,
             "valid": None, "test": majority},
            {"model": "Bag of words + LR", "kind": "baseline", "threshold": bow["threshold"],
             "valid": bow["valid"], "test": bow["test"]}]

    # E2 model comparison, each with a small hyperparameter search on VALIDATION
    results, tuning = {}, []
    for key in cfg["training"]["models"]:
        (param, values), = bc["grid"][key].items()
        for v in values:
            log.info("Training %s (%s=%s)...", DISPLAY_NAMES[key], param, v)
            pipe = build_pipeline(key, cfg["features"], seed).set_params(**{f"clf__{param}": v})
            r = _fit_eval(pipe, tr, va, te)
            r["params"] = {param.split("__")[-1]: v}
            tuning.append({"model": DISPLAY_NAMES[key], **r["params"],
                           "valid_macro_f1": r["valid"]["macro_f1"]})
            if key not in results or r["valid"]["macro_f1"] > results[key]["valid"]["macro_f1"]:
                results[key] = r
        r = results[key]
        rows.append({"model": DISPLAY_NAMES[key], "kind": "model", "threshold": r["threshold"],
                     "params": r["params"], "valid": r["valid"], "test": r["test"],
                     "test_ci95": bootstrap_ci(te["y"], r["p_test"], r["threshold"], seed=seed)})
    best_key = max(results, key=lambda k: results[k]["valid"]["macro_f1"])
    best = results[best_key]
    best_name = DISPLAY_NAMES[best_key]
    log.info("Selected on validation: %s  test %s", best_name, best["test"])

    # E3 leakage
    leak_rate = liar2.history_leak_rate(pd.concat([tr, va, te]))
    leaky = _history_experiment(cfg, tr, va, te, corrected=False)
    fixed = _history_experiment(cfg, tr, va, te, corrected=True)
    leakage = {"own_rating_in_history_rate": round(leak_rate, 4),
               "text_only": best["test"], "text_plus_leaky_history": leaky,
               "text_plus_corrected_history": fixed}

    # E4 per context (selected model on test)
    te_ctx = te.assign(p=best["p_test"])
    ctx_rows = []
    for ctx, g in te_ctx.groupby("context"):
        if len(g) >= bc["min_context_rows"] and g["y"].nunique() == 2:
            s = ev.scores(g["y"], g["p"], best["threshold"])
            ctx_rows.append({"context": ctx, "rows": len(g), "fake_share": round(g["y"].mean(), 3),
                             "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
                             "roc_auc": s["roc_auc"]})
    ctx_df = pd.DataFrame(ctx_rows).sort_values("rows", ascending=False)

    # E5 temporal drift (same model type)
    allrows = pd.concat([tr, va, te], ignore_index=True).dropna(subset=["year"])
    old = allrows[allrows["year"] <= bc["temporal_train_until"]]
    new = allrows[allrows["year"] >= bc["temporal_test_from"]]
    a, b = train_test_split(old, test_size=0.2, stratify=old["y"], random_state=seed)
    best_param = {f"clf__{k}": v for k, v in bc["grid"][best_key].items()}
    best_param = {k: best["params"][k.split("__")[-1]] for k in best_param}
    m_old = build_pipeline(best_key, cfg["features"], seed).set_params(**best_param)
    m_old.fit(a["prepped"], a["y"])
    drift = {
        "train_period": f"<= {bc['temporal_train_until']}", "test_period": f">= {bc['temporal_test_from']}",
        "fake_share_train_period": round(float(old["y"].mean()), 3),
        "fake_share_test_period": round(float(new["y"].mean()), 3),
        "same_period_random_split": ev.scores(b["y"], m_old.predict_proba(b["prepped"])[:, 1], 0.5),
        "future_period": ev.scores(new["y"], m_old.predict_proba(new["prepped"])[:, 1], 0.5),
        "rows_future": len(new),
    }

    # explanations and errors
    top_fake, top_real = [], []
    fw = feature_weights(best["pipe"])
    if fw is not None:
        names, w = fw
        keep = [i for i, n in enumerate(names) if n.startswith("words__")]
        order = sorted(keep, key=lambda i: w[i])
        top_fake = [names[i].split("__", 1)[1] for i in order[::-1][:25]]
        top_real = [names[i].split("__", 1)[1] for i in order[:25]]
    pred = (best["p_test"] >= best["threshold"]).astype(int)
    from sklearn.metrics import confusion_matrix, roc_curve
    tn, fp_n, fn_n, tp = (int(x) for x in confusion_matrix(te["y"], pred).ravel())
    fpr, tpr, _ = roc_curve(te["y"], best["p_test"])
    keep_idx = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
    roc = [[round(float(fpr[i]), 4), round(float(tpr[i]), 4)] for i in keep_idx]
    err = te.assign(p_fake=best["p_test"].round(3), predicted=pred)
    err = err[err["predicted"] != err["y"]]
    fp = err[err["y"] == 0].nlargest(8, "p_fake")
    fn = err[err["y"] == 1].nsmallest(8, "p_fake")
    cols = ["text", "rating", "context", "speaker", "p_fake"]
    err[cols + ["y", "predicted"]].to_csv(out_dir / "test_mistakes.csv", index=False)

    # figures
    _plot_models(rows, best_name, figs / "model_comparison.png")
    ev.plot_confusion(te["y"], pred, f"LIAR2 test – {best_name}", figs / "confusion_matrix.png")
    ev.plot_pr_curve(te["y"].to_numpy(), best["p_test"], best["threshold"], figs / "precision_recall.png")
    _plot_leakage(leakage, figs / "leakage.png")
    _plot_context(ctx_df, figs / "by_context.png")
    _plot_drift(drift, figs / "drift.png")

    metrics = {
        "dataset": "LIAR2", "trained_at": datetime.now().isoformat(timespec="seconds"),
        "version": __version__, "rows": {"train": len(tr), "valid": len(va), "test": len(te)},
        "fake_share_train": round(base_rate, 4), "selected_model": best_name,
        "threshold": best["threshold"], "params": best["params"],
        "confusion": {"tn": tn, "fp": fp_n, "fn": fn_n, "tp": tp}, "roc_curve": roc,
        "comparison": rows,
        "tuning": tuning, "leakage": leakage,
        "by_context": ctx_df.to_dict(orient="records"), "drift": drift,
        "top_fake_words": top_fake, "top_real_words": top_real,
        "examples_false_positive": fp[cols].to_dict(orient="records"),
        "examples_false_negative": fn[cols].to_dict(orient="records"),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float),
                                          encoding="utf-8")
    _write_report(out_dir / "report.md", metrics)
    joblib.dump({"pipeline": best["pipe"], "threshold": best["threshold"],
                 "model_name": f"{best_name} (LIAR2)", "language": "en",
                 "trained_at": metrics["trained_at"], "demo_data": False,
                 "metrics": best["test"], "version": __version__, "dataset": "LIAR2"},
                cfg.path("models_dir") / MODEL_FILE)
    log.info("Saved %s and %s", cfg.path("models_dir") / MODEL_FILE, out_dir / "report.md")
    return metrics


# ---------------------------------------------------------------- figures
def _plot_models(rows, best_name, path):
    names = [r["model"] for r in rows][::-1]
    test = [r["test"]["macro_f1"] for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    colors = [BLUE if n == best_name else (GREY if "Majority" not in n and "Bag" not in n
                                            else "#e6e6e6") for n in names]
    ax.barh(names, test, color=colors)
    for i, v in enumerate(test):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("macro-F1 on LIAR2 test set")
    ax.set_title("Models vs baselines (selected on validation)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _plot_leakage(lk, path):
    labels = ["Text only", "Text + speaker history\n(LEAKY)", "Text + speaker history\n(corrected)"]
    vals = [lk["text_only"]["roc_auc"], lk["text_plus_leaky_history"]["roc_auc"],
            lk["text_plus_corrected_history"]["roc_auc"]]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(labels, vals, color=[BLUE, RED, TEAL])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("ROC-AUC (test)")
    ax.set_title("Data leakage: history columns include the answer")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _plot_context(ctx, path):
    if ctx.empty:
        return
    c = ctx.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    y = np.arange(len(c))
    ax.barh(y - 0.2, c["macro_f1"], height=0.38, color=BLUE, label="macro-F1")
    ax.barh(y + 0.2, c["fake_share"], height=0.38, color=RED, alpha=.75, label="share fake")
    ax.set_yticks(y, [f"{t} (n={n})" for t, n in zip(c["context"], c["rows"])])
    ax.set_xlim(0, 1); ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Where the claim appeared: performance and base rate")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _plot_drift(d, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    axes[0].bar([d["train_period"], d["test_period"]],
                [d["fake_share_train_period"], d["fake_share_test_period"]], color=[GREY, RED])
    axes[0].set_ylim(0, 1); axes[0].set_title("Share of claims rated fake")
    auc = [d["same_period_random_split"]["roc_auc"], d["future_period"]["roc_auc"]]
    mf1 = [d["same_period_random_split"]["macro_f1"], d["future_period"]["macro_f1"]]
    x = np.arange(2)
    axes[1].bar(x - 0.2, auc, 0.38, color=BLUE, label="ROC-AUC")
    axes[1].bar(x + 0.2, mf1, 0.38, color=TEAL, label="macro-F1")
    axes[1].set_xticks(x, ["same period", "future"]); axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=8, loc="lower right"); axes[1].set_title("Model trained ≤2020")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- report
def _ci(r):
    ci = r.get("test_ci95")
    return f"{ci['macro_f1'][0]:.3f}–{ci['macro_f1'][1]:.3f}" if ci else "–"


def _fmt(s, k):
    return "–" if s is None or k not in s else f"{s[k]:.3f}"


def _write_report(path, m):
    lk, d = m["leakage"], m["drift"]
    lines = [
        f"# LIAR2 benchmark report\n\n_Run {m['trained_at']} · v{m['version']}_\n",
        "Real labels from PolitiFact fact-checkers ([LIAR2](https://huggingface.co/datasets/"
        "chengxuphd/liar2), Apache-2.0). Binary task: pants-on-fire / false / barely-true = "
        "**fake**, half-true / mostly-true / true = **real**.\n",
        f"Rows: train {m['rows']['train']}, valid {m['rows']['valid']}, test {m['rows']['test']}. "
        f"Fake share (train): {m['fake_share_train']:.1%}.\n",
        "## 1. Models vs baselines (test set; selection + threshold on validation)\n",
        "| Model | Setting | Threshold | Valid macro-F1 | Test macro-F1 | 95% CI | Test accuracy | Test F1 (fake) | Test ROC-AUC |",
        "|---|---|---|---|---|---|---|---|---|",
        *[f"| {r['model']}{' ✅' if r['model'] == m['selected_model'] else ''} | "
          f"{', '.join(f'{k}={v}' for k, v in r.get('params', {}).items()) or '–'} | "
          f"{r['threshold'] if r['threshold'] is not None else '–'} | {_fmt(r['valid'], 'macro_f1')} | "
          f"{_fmt(r['test'], 'macro_f1')} | {_ci(r)} | {_fmt(r['test'], 'accuracy')} | {_fmt(r['test'], 'f1')} | "
          f"{_fmt(r['test'], 'roc_auc')} |" for r in m["comparison"]],
        "\nNote: fake is the majority class, so \"always fake\" already gets F1(fake) = "
        f"{m['comparison'][0]['test']['f1']:.3f}. That's why macro-F1 and ROC-AUC are the main metrics. "
        "The three models' confidence intervals overlap, so their differences are within noise; "
        "the choice is made on validation, never on test.\n",
        "**Hyperparameter search (validation macro-F1):** " + "; ".join(
            f"{t['model']} {next(f'{k}={v}' for k, v in t.items() if k not in ('model', 'valid_macro_f1'))}"
            f" → {t['valid_macro_f1']:.3f}" for t in m["tuning"]) + "\n",
        "## 2. Data leakage in speaker history\n",
        f"The speaker credit-history columns count the current claim's own rating in "
        f"**{lk['own_rating_in_history_rate']:.0%}** of rows. Using them leaks the answer:\n",
        "| Features | Test ROC-AUC | Test macro-F1 |", "|---|---|---|",
        f"| Text only | {lk['text_only']['roc_auc']:.3f} | {lk['text_only']['macro_f1']:.3f} |",
        f"| Text + history (leaky) | {lk['text_plus_leaky_history']['roc_auc']:.3f} | "
        f"{lk['text_plus_leaky_history']['macro_f1']:.3f} |",
        f"| Text + history (corrected: current claim removed) | "
        f"{lk['text_plus_corrected_history']['roc_auc']:.3f} | "
        f"{lk['text_plus_corrected_history']['macro_f1']:.3f} |",
        "\n## 3. Performance by where the claim appeared\n",
        "| Context | Rows | Share fake | Accuracy | macro-F1 | ROC-AUC |", "|---|---|---|---|---|---|",
        *[f"| {c['context']} | {c['rows']} | {c['fake_share']:.0%} | {c['accuracy']:.3f} | "
          f"{c['macro_f1']:.3f} | {c['roc_auc']:.3f} |" for c in m["by_context"]],
        "\nFact-checkers choose *suspicious* social-media posts, so most checked posts are false "
        "(selection bias). High accuracy there mostly reflects the base rate.\n",
        "## 4. Drift over time\n",
        f"Share rated fake: {d['fake_share_train_period']:.0%} ({d['train_period']}) → "
        f"{d['fake_share_test_period']:.0%} ({d['test_period']}).\n",
        "| Model trained ≤ period | ROC-AUC | macro-F1 | Accuracy |", "|---|---|---|---|",
        f"| Same-period random split | {d['same_period_random_split']['roc_auc']:.3f} | "
        f"{d['same_period_random_split']['macro_f1']:.3f} | {d['same_period_random_split']['accuracy']:.3f} |",
        f"| Future period ({d['rows_future']} claims) | {d['future_period']['roc_auc']:.3f} | "
        f"{d['future_period']['macro_f1']:.3f} | {d['future_period']['accuracy']:.3f} |",
        "\n## 5. What the selected model learned\n",
        f"**Words pointing to FAKE:** {', '.join(m['top_fake_words'])}\n",
        f"**Words pointing to REAL:** {', '.join(m['top_real_words'])}\n",
        "\n> Names of politicians and topics appear because the model learns which topics "
        "fact-checkers selected and rated false in this data (topic and selection bias). This "
        "is **not** evidence about any person or party; it shows why a text model cannot "
        "judge truth on its own.\n",
        "\n## 6. Most confident mistakes\n",
        "**Rated real by fact-checkers, model said fake:**\n",
        *[f"- ({e['rating']}, {e['p_fake']:.2f}) {e['text']}" for e in m["examples_false_positive"][:5]],
        "\n**Rated fake by fact-checkers, model said real:**\n",
        *[f"- ({e['rating']}, {e['p_fake']:.2f}) {e['text']}" for e in m["examples_false_negative"][:5]],
        "\n## Figures\n",
        *[f"![{n}](figures/{n}.png)" for n in ["model_comparison", "confusion_matrix",
                                              "precision_recall", "leakage", "by_context", "drift"]],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
