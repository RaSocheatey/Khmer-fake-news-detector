"""Command-line interface:  kfn <command>   (or: python -m khmer_fakenews <command>)

  kfn demo                       download news, build dataset, train (one shot)
  kfn benchmark                  LIAR2 benchmark: real fact-checker labels, real results
  kfn get-news --n 1500          real news examples
  kfn collect-factchecks --images
  kfn build-dataset
  kfn train
  kfn predict "<Khmer text>"     (--model liar2 for English)
  kfn match "<Khmer text>" [--semantic]
  kfn check-image photo.jpg
  kfn info                       show the current model's metrics
  kfn serve                      web app + REST API on http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .config import load_config

RISK_ICON = {"high": "🔴 HIGH", "medium": "🟠 MEDIUM", "low": "🟢 LOW"}


def _cmd_get_news(cfg, a):
    from .data.real_news import build_real_news
    build_real_news(cfg, a.n)


def _cmd_collect(cfg, a):
    from .data.factchecks import collect
    collect(cfg, a.pages, a.images)


def _cmd_build(cfg, a):
    from .data.dataset import build_dataset
    build_dataset(cfg)


def _cmd_train(cfg, a):
    from .modeling.train import train
    m = train(cfg)
    print(f"\nBest model: {m['best_model']}  threshold={m['threshold']}")
    print("Test:", json.dumps(m["test"]))
    if m["demo_data"]:
        print("⚠️  Trained with SYNTHETIC demo posts: metrics are not meaningful.")
    print(f"Report: {cfg.path('reports_dir') / 'text_model_report.md'}")


def _cmd_demo(cfg, a):
    if not cfg.path("real_news").exists():
        _cmd_get_news(cfg, argparse.Namespace(n=None))
    _cmd_build(cfg, a)
    _cmd_train(cfg, a)


def _cmd_benchmark(cfg, a):
    from .benchmark.run import run
    m = run(cfg)
    sel = next(r for r in m["comparison"] if r["model"] == m["selected_model"])
    print(f"\nLIAR2 benchmark: selected {m['selected_model']} (threshold {m['threshold']})")
    print("Test:", json.dumps(sel["test"]))
    lk = m["leakage"]
    print(f"Leakage check: AUC text {lk['text_only']['roc_auc']:.3f} | + leaky history "
          f"{lk['text_plus_leaky_history']['roc_auc']:.3f} | + corrected "
          f"{lk['text_plus_corrected_history']['roc_auc']:.3f}")
    print(f"Report: {cfg.path('reports_dir') / 'benchmark' / 'report.md'}")


def _cmd_predict(cfg, a):
    from .modeling.predict import Predictor
    p = Predictor(cfg, model=a.model).predict(a.text)
    if a.json:
        print(json.dumps(p.__dict__, ensure_ascii=False, indent=2))
        return
    print(f"Fake-news risk: {p.probability:.0%}  {RISK_ICON[p.risk]}")
    if p.top_words and p.risk != "low":
        print("Words behind the score:", ", ".join(f"{w} ({d:.0%})" for w, d in p.top_words))
    if p.signals:
        print("Warning signs:", ", ".join(f"{k}×{v}" for k, v in p.signals.items()))


def _cmd_match(cfg, a):
    from .matching import ClaimMatcher
    m = ClaimMatcher(cfg, semantic=a.semantic)
    print(f"Known false claims in database: {len(m)}")
    for r in m.search(a.text, top_k=a.top).itertuples():
        print(f"[{r.similarity:.2f}] {r.verdict} | {str(r.claim)[:100]} {r.link}")


def _cmd_image(cfg, a):
    from PIL import Image

    from .vision import ImageIndex, ela
    vc = cfg["vision"]
    img = Image.open(a.path)
    idx = ImageIndex.from_folder(cfg.path("known_images"))
    hits = idx.search(img, vc["phash_max_distance"])
    print(f"Known fake images: {len(idx)}")
    print("Match:", ", ".join(f"{n} (distance {d}/64)" for n, d in hits) if hits else "none")
    heat, score = ela(img, vc["ela_quality"], vc["ela_scale"])
    out = Path(a.path).with_name(Path(a.path).stem + "_ela.png")
    heat.save(out)
    print(f"ELA score {score}; heatmap -> {out}")


def _cmd_info(cfg, a):
    f = cfg.path("reports_dir") / "metrics.json"
    if f.exists():
        m = json.loads(f.read_text(encoding="utf-8"))
        print("Khmer model:", json.dumps({k: m[k] for k in ("trained_at", "demo_data", "rows",
                                                            "best_model", "threshold", "test")},
                                         indent=2))
    else:
        print("Khmer model: not trained yet. Run: kfn demo")
    b = cfg.path("reports_dir") / "benchmark" / "metrics.json"
    if b.exists():
        m = json.loads(b.read_text(encoding="utf-8"))
        sel = next(r for r in m["comparison"] if r["model"] == m["selected_model"])
        print("LIAR2 benchmark:", m["selected_model"], json.dumps(sel["test"]))
    else:
        print("LIAR2 benchmark: not run yet. Run: kfn benchmark")


def _cmd_serve(cfg, a):
    import uvicorn

    from .api import create_app
    if not (cfg.root / "web" / "dist").exists():
        print("Note: web/dist not found, serving the API only. Build the web app with:\n"
              "  cd web && npm ci && npm run build")
    print(f"Khmer Fake News Detector on http://{a.host}:{a.port}  (API docs: /docs)")
    uvicorn.run(create_app(cfg), host=a.host, port=a.port, log_level="warning")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kfn", description="Khmer Fake News Detector")
    p.add_argument("--config", help="path to config.yaml (default: configs/config.yaml)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("get-news", help="download real Khmer news examples")
    s.add_argument("--n", type=int, default=None)
    s.set_defaults(func=_cmd_get_news)
    s = sub.add_parser("collect-factchecks", help="collect Fact Crescendo Cambodia fact-checks")
    s.add_argument("--pages", type=int, default=None)
    s.add_argument("--images", action="store_true", help="also download fact-check images")
    s.set_defaults(func=_cmd_collect)
    sub.add_parser("build-dataset", help="merge, balance, segment").set_defaults(func=_cmd_build)
    sub.add_parser("train", help="compare models, evaluate, save").set_defaults(func=_cmd_train)
    sub.add_parser("demo", help="get-news + build-dataset + train").set_defaults(func=_cmd_demo)
    sub.add_parser("benchmark", help="LIAR2 benchmark: real labels, real results"
                   ).set_defaults(func=_cmd_benchmark)
    s = sub.add_parser("predict", help="score a post")
    s.add_argument("text")
    s.add_argument("--model", choices=["khmer", "liar2"], default="khmer",
                   help="khmer (default) or liar2 (English benchmark model)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=_cmd_predict)
    s = sub.add_parser("match", help="find similar debunked claims")
    s.add_argument("text")
    s.add_argument("--top", type=int, default=3)
    s.add_argument("--semantic", action="store_true")
    s.set_defaults(func=_cmd_match)
    s = sub.add_parser("check-image", help="pHash match + ELA heatmap")
    s.add_argument("path")
    s.set_defaults(func=_cmd_image)
    sub.add_parser("info", help="show current model metrics").set_defaults(func=_cmd_info)
    for name in ("serve", "app"):
        helptext = "run the web app + REST API" + (" (alias)" if name == "app" else "")
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--host", default="127.0.0.1")
        s.add_argument("--port", type=int, default=8000)
        s.set_defaults(func=_cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s | %(message)s")
    logging.getLogger("khmer-nltk").setLevel(logging.WARNING)
    args.func(load_config(args.config), args)
    return 0
