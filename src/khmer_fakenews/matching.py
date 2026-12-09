"""Claim matching: "has this story already been debunked?"

False stories are re-posted again and again. Fact-checkers first search for
an existing debunk before investigating. We do the same: compare the new post
with every known false claim and return the closest ones.

* Default: TF-IDF on character 2-4-grams + cosine similarity. Works for any
  script (Khmer or English), tolerant to small rewording and typos.
* --semantic: multilingual sentence embeddings (intfloat/multilingual-e5-small)
  compare *meaning*, so a Khmer post can match an English fact-check.
  Requires `pip install -e ".[semantic]"`.
"""
from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import Config
from .text import clean

DB_COLUMNS = ["claim", "verdict", "link", "origin"]


def load_known_claims(cfg: Config) -> pd.DataFrame:
    rows: list[dict] = []
    fc_path = cfg.path("factchecks")
    if fc_path.exists():
        fc = pd.read_csv(fc_path).fillna("")
        for r in fc[fc["verdict"] != ""].itertuples():
            rows.append({"claim": f"{r.title}. {r.claim_excerpt}", "verdict": r.verdict,
                         "link": r.link, "origin": "Fact Crescendo Cambodia"})
    ds_path = cfg.path("dataset")
    if ds_path.exists():
        ds = pd.read_csv(ds_path)
        for r in ds[ds["label"] == 1].itertuples():
            rows.append({"claim": r.text, "verdict": "labelled false", "link": "",
                         "origin": r.source})
    return pd.DataFrame(rows, columns=DB_COLUMNS)


class ClaimMatcher:
    def __init__(self, cfg: Config, db: pd.DataFrame | None = None, semantic: bool = False):
        self.cfg = cfg
        self.db = (load_known_claims(cfg) if db is None else db).reset_index(drop=True)
        self.semantic = semantic and not self.db.empty
        if self.db.empty:
            return
        texts = [clean(t) for t in self.db["claim"]]
        if self.semantic:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(cfg["matching"]["semantic_model"])
            self._vectors = self._model.encode([f"query: {t}" for t in texts],
                                               normalize_embeddings=True)
        else:
            self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
            self._vectors = self._vec.fit_transform(texts)

    def __len__(self) -> int:
        return len(self.db)

    def search(self, text: str, top_k: int = 3, min_similarity: float = 0.0) -> pd.DataFrame:
        if self.db.empty or not clean(text):
            return pd.DataFrame(columns=[*DB_COLUMNS, "similarity"])
        q = clean(text)
        qv = (self._model.encode([f"query: {q}"], normalize_embeddings=True)
              if self.semantic else self._vec.transform([q]))
        sims = cosine_similarity(qv, self._vectors)[0]
        out = self.db.assign(similarity=sims.round(3))
        out = out[out["similarity"] >= min_similarity]
        return out.sort_values("similarity", ascending=False).head(top_k)
