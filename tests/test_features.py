import numpy as np

from khmer_fakenews.features import FEATURE_NAMES, StyleFeatures, signals_found, style_vector


def test_style_vector_length():
    assert len(style_vector("any text")) == len(FEATURE_NAMES)


def test_detects_scam_signals():
    s = signals_found("ប្រញាប់ ចែក លុយ 100 ដុល្លារ ចុច លីង !")
    assert s["urgency"] >= 1 and s["money"] >= 2 and s["action"] >= 2
    assert s["exclamations"] == 1


def test_neutral_news_has_few_signals():
    assert sum(signals_found("ក្រសួង បាន ប្រកាស ថវិកា ថ្មី ។").values()) == 0


def test_transformer_is_log_scaled():
    X = StyleFeatures().fit_transform(["! ! !", "ok"])
    assert X.shape == (2, len(FEATURE_NAMES))
    assert np.isclose(X[0, FEATURE_NAMES.index("exclamations")], np.log1p(3))
