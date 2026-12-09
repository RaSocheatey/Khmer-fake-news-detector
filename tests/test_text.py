from khmer_fakenews.text import clean, segment, tokenize


def test_clean_removes_zero_width_spaces():
    assert "​" not in clean("ព័ត៌មាន​ថ្មី")


def test_clean_normalises_khmer_digits_and_urls():
    assert clean("១០០ https://x.com/a") == "100 URL"


def test_clean_handles_none_and_empty():
    assert clean(None) == "" and tokenize("   ") == []


def test_segment_splits_khmer_words():
    words = segment("ផឹកទឹកក្តៅ").split()
    assert len(words) >= 2
    assert "".join(words) == "ផឹកទឹកក្តៅ"
