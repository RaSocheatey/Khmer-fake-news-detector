"""Collect fact-checked claims from Fact Crescendo Cambodia.

The site runs WordPress, which exposes a public JSON API
(/wp-json/wp/v2/posts). Reading it is lighter for the site than scraping
HTML. We wait between requests and identify ourselves in the User-Agent.
Credit Fact Crescendo whenever you use this data (research use).
"""
from __future__ import annotations

import html
import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests

from ..config import Config

log = logging.getLogger(__name__)
HEADERS = {"User-Agent": "khmer-fake-news-detector (student research project)"}
VERDICT_WORDS = ["false", "misleading", "altered", "satire", "fake", "missing context",
                 "partly false", "scam", "មិនពិត", "បំភាន់", "ក្លែងក្លាយ"]


def strip_html(s: str | None) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def verdict_of(cat_ids: list[int], categories: dict[int, str]) -> str:
    for cid in cat_ids:
        name = categories.get(cid, "")
        if any(w in name.lower() for w in VERDICT_WORDS):
            return name
    return ""


def _get(session: requests.Session, url: str, **params) -> requests.Response:
    return session.get(url, params=params, headers=HEADERS, timeout=30)


def fetch_categories(session: requests.Session, base: str, delay: float) -> dict[int, str]:
    cats: dict[int, str] = {}
    page = 1
    while True:
        r = _get(session, f"{base}/categories", per_page=100, page=page)
        if r.status_code != 200 or not r.json():
            break
        cats.update({c["id"]: html.unescape(c["name"]) for c in r.json()})
        page += 1
        time.sleep(delay)
    return cats


def parse_post(p: dict, categories: dict[int, str]) -> dict:
    return {
        "title": strip_html(p.get("title", {}).get("rendered")),
        "verdict": verdict_of(p.get("categories", []), categories),
        "date": (p.get("date") or "")[:10],
        "link": p.get("link", ""),
        "claim_excerpt": strip_html(p.get("excerpt", {}).get("rendered"))[:500],
        "image_url": p.get("jetpack_featured_media_url") or "",
    }


def collect(cfg: Config, pages: int | None = None, images: bool = False) -> pd.DataFrame:
    fc = cfg["factchecks"]
    base, delay = fc["base_url"], fc["delay_seconds"]
    session = requests.Session()
    categories = fetch_categories(session, base, delay)
    log.info("Found %d categories", len(categories))

    rows = []
    for page in range(1, (pages or fc["pages"]) + 1):
        r = _get(session, f"{base}/posts", per_page=fc["per_page"], page=page,
                 _fields="id,date,link,title,excerpt,categories,jetpack_featured_media_url")
        if r.status_code != 200:
            log.info("Stopped at page %d (HTTP %d)", page, r.status_code)
            break
        rows += [parse_post(p, categories) for p in r.json()]
        log.info("page %d: %d articles so far", page, len(rows))
        time.sleep(delay)

    df = pd.DataFrame(rows, columns=["title", "verdict", "date", "link",
                                     "claim_excerpt", "image_url"])
    df.to_csv(cfg.path("factchecks"), index=False)
    log.info("Saved %d fact-checks -> %s", len(df), cfg.path("factchecks"))
    if images:
        download_images(df, cfg.path("known_images"), session, delay)
    return df


def download_images(df: pd.DataFrame, folder: Path, session: requests.Session,
                    delay: float) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    saved = 0
    for i, row in df[(df["verdict"] != "") & (df["image_url"] != "")].iterrows():
        ext = Path(row["image_url"].split("?")[0]).suffix or ".jpg"
        path = folder / f"factcheck_{i}{ext}"
        if path.exists():
            continue
        try:
            r = session.get(row["image_url"], headers=HEADERS, timeout=30)
            r.raise_for_status()
            path.write_bytes(r.content)
            saved += 1
        except requests.RequestException as e:
            log.warning("skip image %s: %s", row["image_url"], e)
        time.sleep(delay)
    log.info("Downloaded %d images -> %s", saved, folder)
    return saved
