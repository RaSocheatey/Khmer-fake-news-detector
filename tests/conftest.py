"""Shared fixtures: an isolated temporary project so tests never touch real data."""
import shutil
from pathlib import Path

import pandas as pd
import pytest

from khmer_fakenews.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def tmp_project(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    shutil.copy(ROOT / "configs" / "config.yaml", tmp_path / "configs" / "config.yaml")
    monkeypatch.setenv("KFN_ROOT", str(tmp_path))
    return load_config()


@pytest.fixture()
def demo_posts() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "demo" / "demo_fake_seed.csv")


REAL_SENTENCES = [
    "ក្រសួងសុខាភិបាលបានប្រកាសថា មន្ទីរពេទ្យខេត្តនឹងបើកផ្នែកថ្មីសម្រាប់ព្យាបាលកុមារ។",
    "រាជរដ្ឋាភិបាលបានអនុម័តថវិកាសម្រាប់ការសាងសង់ផ្លូវជនបទនៅក្នុងខេត្តចំនួនបី។",
    "ក្រុមហ៊ុនទេសចរណ៍រាយការណ៍ថា ចំនួនភ្ញៀវទេសចរកើនឡើងកាលពីខែមុន។",
    "សាលារៀនចំនួនដប់ត្រូវបានជួសជុលឡើងវិញ ដើម្បីត្រៀមចូលឆ្នាំសិក្សាថ្មី។",
    "ធនាគារជាតិបានចេញរបាយការណ៍អំពីអត្រាប្តូរប្រាក់ប្រចាំសប្តាហ៍។",
]


@pytest.fixture()
def real_posts() -> pd.DataFrame:
    rows = [f"{s} ករណីទី {i}។" for i in range(8) for s in REAL_SENTENCES]
    return pd.DataFrame({"text": rows, "label": 0, "category": "news", "source": "khmertimes"})
