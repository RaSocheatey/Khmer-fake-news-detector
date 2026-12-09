"""Load configs/config.yaml and resolve paths relative to the project root."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def find_root(start: Path | None = None) -> Path:
    """Project root = first parent folder that contains configs/config.yaml.
    Override with the KFN_ROOT environment variable."""
    if os.environ.get("KFN_ROOT"):
        return Path(os.environ["KFN_ROOT"]).resolve()
    here = (start or Path.cwd()).resolve()
    for folder in [here, *here.parents]:
        if (folder / "configs" / "config.yaml").exists():
            return folder
    return Path(__file__).resolve().parents[2]


class Config(dict):
    """A dict with helpers: cfg.path("dataset") -> absolute Path."""

    def __init__(self, data: dict[str, Any], root: Path):
        super().__init__(data)
        self.root = root

    def path(self, key: str) -> Path:
        return self.root / self["paths"][key]

    def ensure_dirs(self) -> None:
        for rel in self["paths"].values():
            p = self.root / rel
            (p if not p.suffix else p.parent).mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path | None = None) -> Config:
    root = find_root(Path(path).parent.parent if path else None)
    cfg_file = Path(path) if path else root / "configs" / "config.yaml"
    with open(cfg_file, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cfg = Config(data, root)
    cfg.ensure_dirs()
    return cfg
