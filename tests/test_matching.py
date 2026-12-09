import pandas as pd

from khmer_fakenews.matching import ClaimMatcher

DB = pd.DataFrame({
    "claim": ["ផឹកទឹកក្តៅលាយក្រូចឆ្មារ អាចព្យាបាលជំងឺមហារីកបាន",
              "ចែកលុយ ១០០ ដុល្លារ ចុចលីងនេះ",
              "ទឹកជំនន់ធំនឹងលិចទីក្រុងនៅយប់នេះ"],
    "verdict": ["False"] * 3, "link": [""] * 3, "origin": ["test"] * 3,
})


def test_paraphrase_ranks_first(tmp_project):
    m = ClaimMatcher(tmp_project, db=DB)
    top = m.search("ឮថាទឹកក្តៅលាយក្រូចឆ្មារព្យាបាលមហារីក", top_k=1)
    assert "មហារីក" in top.iloc[0]["claim"]
    assert top.iloc[0]["similarity"] > 0.3


def test_min_similarity_filters(tmp_project):
    m = ClaimMatcher(tmp_project, db=DB)
    assert m.search("ការប្រកួតបាល់ទាត់", min_similarity=0.9).empty


def test_empty_database(tmp_project):
    m = ClaimMatcher(tmp_project)  # no factchecks / dataset in temp project
    assert len(m) == 0 and m.search("anything").empty
