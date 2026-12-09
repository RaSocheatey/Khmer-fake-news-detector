"""Feature extraction + candidate classifiers as scikit-learn Pipelines.

Text -> numbers, three complementary views combined with a FeatureUnion:
  words : TF-IDF of segmented Khmer words and word pairs
  chars : TF-IDF of 2-4 character pieces (robust to typos / segmentation errors)
  style : hand-crafted signals from features.py
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from ..features import StyleFeatures, split_words

DISPLAY_NAMES = {
    "naive_bayes": "Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
}


def make_features(fcfg: dict) -> FeatureUnion:
    return FeatureUnion([
        ("words", TfidfVectorizer(tokenizer=split_words, token_pattern=None, lowercase=False,
                                  ngram_range=tuple(fcfg["word_ngram"]), min_df=fcfg["min_df"],
                                  sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(fcfg["char_ngram"]),
                                  min_df=fcfg["min_df"], sublinear_tf=True,
                                  max_features=fcfg["max_char_features"])),
        ("style", Pipeline([("counts", StyleFeatures()), ("scale", MaxAbsScaler())])),
    ])


def _classifiers(seed: int) -> dict[str, Callable[[], object]]:
    return {
        "naive_bayes": lambda: ComplementNB(alpha=0.5),
        "logistic_regression": lambda: LogisticRegression(
            max_iter=3000, class_weight="balanced", C=4, random_state=seed),
        # SVMs output scores, not probabilities -> calibrate with Platt scaling
        "linear_svm": lambda: CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", C=0.5, random_state=seed), cv=3),
    }


def build_pipeline(name: str, fcfg: dict, seed: int = 42) -> Pipeline:
    return Pipeline([("features", make_features(fcfg)), ("clf", _classifiers(seed)[name]())])


def feature_weights(pipe: Pipeline) -> tuple[np.ndarray, np.ndarray] | None:
    """(feature_names, weight) where weight > 0 pushes towards FAKE.
    Works for Logistic Regression, Naive Bayes and calibrated SVM."""
    clf = pipe.named_steps["clf"]
    names = pipe.named_steps["features"].get_feature_names_out()
    if hasattr(clf, "coef_"):
        w = clf.coef_[0]
    elif hasattr(clf, "feature_log_prob_"):  # ComplementNB: jll = X @ flp.T
        w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    elif hasattr(clf, "calibrated_classifiers_"):
        w = np.mean([c.estimator.coef_[0] for c in clf.calibrated_classifiers_], axis=0)
    else:
        return None
    return names, w
