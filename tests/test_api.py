"""REST API tests with FastAPI's TestClient on a small temporary project."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from khmer_fakenews.api import create_app
from khmer_fakenews.data.dataset import build_dataset
from khmer_fakenews.modeling.train import train


@pytest.fixture()
def client(tmp_project, demo_posts, real_posts):
    cfg = tmp_project
    cfg["training"]["cv_folds"] = 3
    real_posts.to_csv(cfg.path("real_news"), index=False)
    demo_posts.to_csv(cfg.path("demo_seed"), index=False)
    build_dataset(cfg)
    train(cfg)
    (cfg.root / "examples").mkdir()
    Image.new("RGB", (64, 48), "red").save(cfg.root / "examples" / "red.jpg")
    return TestClient(create_app(cfg))


def test_health_and_models(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and "khmer" in h["models"]
    models = {m["id"]: m for m in client.get("/api/models").json()}
    assert models["khmer"]["available"] and models["khmer"]["demo_data"]
    assert not models["liar2"]["available"]  # benchmark not run in this temp project


def test_analyze_returns_scores_tokens_and_matches(client):
    r = client.post("/api/analyze", json={"text": "ប្រញាប់! ចែកលុយ ១០០ ដុល្លារ ចុចលីងនេះ"})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1 and body["risk"] in {"high", "medium", "low"}
    assert body["tokens"] and all(-1 <= t["impact"] <= 1 for t in body["tokens"])
    assert body["signals"].get("money", 0) >= 1
    assert isinstance(body["matches"], list)


def test_analyze_validates_input(client):
    assert client.post("/api/analyze", json={"text": ""}).status_code == 422
    assert client.post("/api/analyze", json={"text": "hi", "model": "nope"}).status_code == 422
    assert client.post("/api/analyze", json={"text": "hi", "model": "liar2"}).status_code == 503


def test_image_endpoint(client):
    buf = io.BytesIO()
    Image.new("RGB", (120, 80), (30, 90, 160)).save(buf, "JPEG")
    r = client.post("/api/image", files={"file": ("a.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["ela_image"].startswith("data:image/png;base64,")
    assert body["width"] == 120 and isinstance(body["matches"], list)
    bad = client.post("/api/image", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert bad.status_code == 400


def test_examples_and_path_safety(client):
    assert client.get("/api/examples").json() == ["red.jpg"]
    assert client.get("/api/examples/red.jpg").status_code == 200
    assert client.get("/api/examples/..%2Fconfigs%2Fconfig.yaml").status_code == 404


def test_reports(client):
    assert client.get("/api/reports/khmer").json()["demo_data"] is True
    assert client.get("/api/reports/benchmark").status_code == 404
