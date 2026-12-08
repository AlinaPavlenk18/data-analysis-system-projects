"""
data.load_movielens

Downloads the public MovieLens dataset from GroupLens (no credentials needed)
and converts it to the POC format (items.csv + interactions.csv).

Presets:
    ml-latest-small   ~100k ratings, 610 users, 9.7k movies  (default, ~1 MB)
    ml-1m             1M ratings, 6k users, 3.9k movies      (~6 MB)
"""

from __future__ import annotations

import io
import re
import zipfile
from typing import Tuple

import pandas as pd
import requests

MOVIELENS_PRESETS = [
    {
        "id": "ml-latest-small",
        "label": "MovieLens Latest Small",
        "url": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
        "desc": "100k оцінок · 610 користувачів · 9.7k фільмів. Швидко тренується.",
    },
    {
        "id": "ml-1m",
        "label": "MovieLens 1M",
        "url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
        "desc": "1M оцінок · 6k користувачів · 3.9k фільмів. Тренування ~1-2 хв.",
    },
]

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def _extract_year(title: str):
    m = _YEAR_RE.search(str(title))
    return int(m.group(1)) if m else None


def _finalize(movies: pd.DataFrame, ratings: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    movies = movies.rename(columns={"movieId": "item_id"})
    movies["year"] = movies["title"].map(_extract_year)
    movies["genres"] = movies["genres"].replace("(no genres listed)", "Unknown")
    ratings = ratings.rename(columns={"userId": "user_id", "movieId": "item_id"})
    items = movies[["item_id", "title", "genres", "year"]]
    inter = ratings[["user_id", "item_id", "rating", "timestamp"]]
    inter = inter[inter["item_id"].isin(items["item_id"])]
    return items.reset_index(drop=True), inter.reset_index(drop=True)


def download(preset_id: str = "ml-latest-small", timeout: int = 120) -> Tuple[pd.DataFrame, pd.DataFrame]:
    preset = next((p for p in MOVIELENS_PRESETS if p["id"] == preset_id), None)
    if preset is None:
        raise ValueError(f"Unknown preset '{preset_id}'")
    resp = requests.get(preset["url"], timeout=timeout)
    resp.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    names = zf.namelist()

    if preset_id == "ml-1m":
        def read_dat(name, cols):
            path = next(n for n in names if n.endswith(name))
            return pd.read_csv(zf.open(path), sep="::", engine="python", names=cols, encoding="latin-1")
        movies = read_dat("movies.dat", ["movieId", "title", "genres"])
        ratings = read_dat("ratings.dat", ["userId", "movieId", "rating", "timestamp"])
    else:
        movies = pd.read_csv(zf.open(next(n for n in names if n.endswith("movies.csv"))))
        ratings = pd.read_csv(zf.open(next(n for n in names if n.endswith("ratings.csv"))))
    return _finalize(movies, ratings)
