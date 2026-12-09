"""Load a trained model and score new posts, with a human-readable explanation."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import joblib

from ..config import Config, load_config
from ..features import signals_found
from ..text import segment
from .train import MODEL_FILE

MODEL_FILES = {"khmer": MODEL_FILE, "liar2": "liar2_model.joblib"}


def _logit(p: float, eps: float = 1e-6) -> float:
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


@dataclass
class Prediction:
    probability: float
    is_fake: bool
    risk: str                      # "high" | "medium" | "low"
    top_words: list[tuple[str, float]] = field(default_factory=list)  # (word, share)
    signals: dict[str, int] = field(default_factory=dict)
    # every token in reading order with its signed impact in [-1, 1]:
    # > 0 pushes towards fake, < 0 towards real (scaled by the largest |impact|)
    tokens: list[tuple[str, float]] = field(default_factory=list)


class Predictor:
    def __init__(self, cfg: Config | None = None, model_path: str | Path | None = None,
                 model: str = "khmer"):
        """model="khmer" (your Khmer model) or "liar2" (English benchmark model)."""
        self.cfg = cfg or load_config()
        path = (Path(model_path) if model_path
                else self.cfg.path("models_dir") / MODEL_FILES[model])
        if not path.exists():
            hint = "kfn benchmark" if model == "liar2" else "kfn demo  (or kfn train)"
            raise FileNotFoundError(f"No model at {path}. Run: {hint}")
        art = joblib.load(path)
        self.language = art.get("language", "km")
        self.pipeline = art["pipeline"]
        self.threshold = art["threshold"]
        self.info = {k: v for k, v in art.items() if k != "pipeline"}

    def _proba(self, segmented: list[str]) -> list[float]:
        return self.pipeline.predict_proba(segmented)[:, 1].tolist()

    def _log_odds(self, segmented: list[str]) -> list[float]:
        """log P(fake)/P(real) without clipping, so explanations work even at ~100%."""
        if hasattr(self.pipeline.named_steps["clf"], "predict_log_proba"):
            lp = self.pipeline.predict_log_proba(segmented)
            return (lp[:, 1] - lp[:, 0]).tolist()
        return [_logit(q) for q in self._proba(segmented)]

    def risk_level(self, p: float) -> str:
        rl = self.cfg["risk_levels"]
        return "high" if p >= rl["high"] else "medium" if p >= rl["medium"] else "low"

    def prepare(self, text: str) -> str:
        if self.language == "en":
            from ..benchmark.liar2 import prep_en
            return prep_en(text)
        return segment(text)

    def predict(self, text: str, explain: bool = True, top_k: int = 6) -> Prediction:
        seg = self.prepare(text)
        p = self._proba([seg])[0]
        top: list[tuple[str, float]] = []
        tokens: list[tuple[str, float]] = []
        if explain and seg:
            # leave-one-word-out: how much does the evidence change without each word?
            # Measured in log-odds, so it still works when p is close to 0% or 100%.
            words = seg.split()
            uniq = list(dict.fromkeys(words))
            variants = [" ".join(x for x in words if x != w) for w in uniq]
            base = self._log_odds([seg])[0]
            drops = dict(zip(uniq, (base - q for q in self._log_odds(variants))))
            positive = [(w, d) for w, d in drops.items() if d > 0.01]
            total = sum(d for _, d in positive) or 1.0
            top = sorted(((w, round(d / total, 3)) for w, d in positive),
                         key=lambda x: -x[1])[:top_k]
            scale = max((abs(d) for d in drops.values()), default=0.0) or 1.0
            tokens = [(w, round(drops[w] / scale, 3)) for w in words]
        return Prediction(probability=round(p, 4), is_fake=p >= self.threshold,
                          risk=self.risk_level(p), top_words=top, signals=signals_found(seg),
                          tokens=tokens)

    def predict_many(self, texts: list[str]) -> list[float]:
        return self._proba([self.prepare(t) for t in texts])
