"""REST API that serves the models to the web app (FastAPI).

Run:  kfn serve            -> http://localhost:8000  (API docs at /docs)

Endpoints
  GET  /api/health                  status + which models are loaded
  GET  /api/models                  model cards (name, metrics, demo flag)
  POST /api/analyze                 {text, model} -> score, per-word impacts, signals, matches
  POST /api/image                   multipart photo -> known-image matches + ELA heatmap
  GET  /api/examples                example photos for the image page
  GET  /api/examples/{name}         one example photo
  GET  /api/reports/benchmark       LIAR2 benchmark metrics
  GET  /api/reports/khmer           Khmer model metrics
If web/dist exists (npm run build), the React app is served at /.
"""
from __future__ import annotations

import base64
import io
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from . import __version__
from .config import Config, load_config
from .matching import ClaimMatcher
from .modeling.predict import Predictor
from .vision import ImageIndex, ela, fingerprint

MAX_TEXT = 5000
MAX_IMAGE_BYTES = 8 * 1024 * 1024
EXAMPLE_EXT = (".jpg", ".jpeg", ".png", ".webp")


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    model: Literal["khmer", "liar2"] = "khmer"


class Resources:
    """Loads models once; missing models are reported, not fatal."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.models: dict[str, Predictor] = {}
        self.errors: dict[str, str] = {}
        for key in ("khmer", "liar2"):
            try:
                self.models[key] = Predictor(cfg, model=key)
            except FileNotFoundError as e:
                self.errors[key] = str(e)
        self.matcher = ClaimMatcher(cfg)
        self.images = ImageIndex.from_folder(cfg.path("known_images"))

    def model(self, key: str) -> Predictor:
        if key not in self.models:
            raise HTTPException(503, self.errors.get(key, f"Model {key} not available"))
        return self.models[key]


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or load_config()
    app = FastAPI(title="Khmer Fake News Detector API", version=__version__,
                  description="Risk hints for misleading posts: text model, claim matching "
                              "and image forensics.")
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                       allow_methods=["*"], allow_headers=["*"])

    @lru_cache(maxsize=1)
    def res() -> Resources:
        return Resources(cfg)

    @app.get("/api/health")
    def health():
        r = res()
        return {"status": "ok", "version": __version__, "models": sorted(r.models),
                "known_claims": len(r.matcher), "known_images": len(r.images)}

    @app.get("/api/models")
    def models():
        r = res()
        out = []
        for key, label, lang in (("khmer", "Khmer model", "km"),
                                 ("liar2", "English benchmark (LIAR2)", "en")):
            p = r.models.get(key)
            out.append({
                "id": key, "label": label, "language": lang, "available": p is not None,
                "error": r.errors.get(key),
                **({k: p.info.get(k) for k in ("model_name", "threshold", "trained_at",
                                               "demo_data", "metrics", "version")} if p else {}),
            })
        return out

    @app.post("/api/analyze")
    def analyze(req: AnalyzeRequest):
        r = res()
        model = r.model(req.model)
        t0 = time.perf_counter()
        pred = model.predict(req.text)
        mc = cfg["matching"]
        hits = r.matcher.search(req.text, top_k=3, min_similarity=mc["show_above"])
        matches = [{"claim": str(h.claim), "verdict": str(h.verdict), "link": str(h.link or ""),
                    "origin": str(h.origin), "similarity": float(h.similarity),
                    "same_story": float(h.similarity) >= mc["same_claim"]}
                   for h in hits.itertuples()]
        return {
            "model": req.model, "model_name": model.info.get("model_name"),
            "demo_data": bool(model.info.get("demo_data")),
            "probability": pred.probability, "risk": pred.risk, "is_fake": pred.is_fake,
            "threshold": model.threshold,
            "risk_levels": cfg["risk_levels"],
            "tokens": [{"text": w, "impact": v} for w, v in pred.tokens],
            "top_words": [{"text": w, "share": v} for w, v in pred.top_words],
            "signals": pred.signals, "matches": matches,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    @app.post("/api/image")
    async def image(file: UploadFile = File(...)):  # noqa: B008 (FastAPI idiom)
        data = await file.read()
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image larger than 8 MB")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError) as e:
            raise HTTPException(400, "Not a readable image") from e
        vc = cfg["vision"]
        r = res()
        hits = r.images.search(img, vc["phash_max_distance"])
        heat, score = ela(img, vc["ela_quality"], vc["ela_scale"])
        preview = img.convert("RGB")
        preview.thumbnail((1200, 1200))
        heat.thumbnail((1200, 1200))
        return {
            "width": img.width, "height": img.height, "phash": str(fingerprint(img)),
            "matches": [{"name": n, "distance": d} for n, d in hits],
            "max_distance": vc["phash_max_distance"], "known_images": len(r.images),
            "ela_score": score, "ela_image": _png_data_url(heat),
            "preview_image": _png_data_url(preview),
        }

    @app.get("/api/examples")
    def examples():
        folder = cfg.root / "examples"
        return sorted(p.name for p in folder.glob("*") if p.suffix.lower() in EXAMPLE_EXT
                      and not p.stem.endswith("_ela"))

    @app.get("/api/examples/{name}")
    def example(name: str):
        folder = (cfg.root / "examples").resolve()
        path = (folder / name).resolve()
        if path.parent != folder or path.suffix.lower() not in EXAMPLE_EXT or not path.exists():
            raise HTTPException(404, "No such example")
        return FileResponse(path)

    @app.get("/api/reports/benchmark")
    def benchmark_report():
        m = _read_json(cfg.path("reports_dir") / "benchmark" / "metrics.json")
        if m is None:
            raise HTTPException(404, "Run: kfn benchmark")
        return m

    @app.get("/api/reports/khmer")
    def khmer_report():
        m = _read_json(cfg.path("reports_dir") / "metrics.json")
        if m is None:
            raise HTTPException(404, "Run: kfn demo")
        return m

    dist = cfg.root / "web" / "dist"
    if dist.exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            f = (dist / path).resolve()
            if path and f.is_file() and dist.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(dist / "index.html")

    return app
