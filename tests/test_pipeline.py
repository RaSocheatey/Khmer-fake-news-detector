"""End-to-end: build dataset -> train -> predict, on a tiny temporary project."""
import json

from khmer_fakenews.cli import main
from khmer_fakenews.data.dataset import build_dataset
from khmer_fakenews.modeling.predict import Predictor
from khmer_fakenews.modeling.train import train


def test_end_to_end(tmp_project, demo_posts, real_posts):
    cfg = tmp_project
    cfg["training"]["cv_folds"] = 3
    real_posts.to_csv(cfg.path("real_news"), index=False)
    demo_posts.to_csv(cfg.path("demo_seed"), index=False)

    df = build_dataset(cfg)
    assert {"text", "label", "segmented", "is_demo"} <= set(df.columns)
    assert df["is_demo"].any()            # no labelled data yet -> demo used
    assert (df["label"] == 0).sum() <= 3 * (df["label"] == 1).sum()

    metrics = train(cfg)
    assert metrics["demo_data"] is True
    assert 0 <= metrics["test"]["f1"] <= 1
    assert (cfg.path("reports_dir") / "figures" / "confusion_matrix.png").exists()
    saved = json.loads((cfg.path("reports_dir") / "metrics.json").read_text(encoding="utf-8"))
    assert saved["best_model"] == metrics["best_model"]

    pred = Predictor(cfg).predict("ប្រញាប់! ចែកលុយ ១០០ ដុល្លារ ចុចលីងនេះ ផ្ញើលេខ OTP")
    assert 0 <= pred.probability <= 1
    assert pred.risk in {"high", "medium", "low"}
    assert pred.signals.get("money", 0) >= 1


def test_labelled_data_replaces_demo(tmp_project, demo_posts, real_posts):
    cfg = tmp_project
    real_posts.to_csv(cfg.path("real_news"), index=False)
    demo_posts.to_csv(cfg.path("demo_seed"), index=False)
    demo_posts.assign(source="facebook").to_csv(cfg.path("labeled"), index=False)  # 40 >= 30
    df = build_dataset(cfg)
    assert not df["is_demo"].any()


def test_cli_help(capsys):
    try:
        main(["--help"])
    except SystemExit as e:
        assert e.code == 0
    assert "kfn" in capsys.readouterr().out
