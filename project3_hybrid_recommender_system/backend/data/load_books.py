"""
data.load_books

Book-Crossing dataset from Kaggle (arashnic/book-recommendation-dataset),
downloaded through kagglehub and converted to the POC format.

Credentials (same as in realestate-poc): KAGGLE_USERNAME / KAGGLE_KEY in the
environment, in backend/.env, or in ~/.kaggle/kaggle.json.

Conversion:
    * only explicit ratings are kept (Book-Rating 1..10; 0 = implicit "seen")
    * ratings are rescaled to the MovieLens 0.5..5 scale (rating / 2)
    * iterative k-core filter: users and books with >= `min_count` ratings
    * the book's author plays the role of "genres" (content feature)
    * Amazon cover URLs from the dataset now return 403 -> Open Library covers by ISBN
    * the dataset has no timestamps -> a random (seeded) order is used,
      so the "temporal" split becomes a random per-user hold-out
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

SLUG = "arashnic/book-recommendation-dataset"
BACKEND_DIR = Path(__file__).resolve().parents[1]


def _load_env_file() -> None:
    for p in (BACKEND_DIR / ".env", BACKEND_DIR.parent / ".env", Path("/app/.env")):
        if not p.exists():
            continue
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip().removeprefix("export ")
            if "=" in line and not line.startswith("#"):
                key, value = line.split("=", 1)
                if key.strip() in {"KAGGLE_USERNAME", "KAGGLE_KEY"} and not os.getenv(key.strip()):
                    os.environ[key.strip()] = value.strip().strip("\"'")
        return


def _k_core(r: pd.DataFrame, min_count: int) -> pd.DataFrame:
    while True:
        u = r.groupby("user_id")["item_id"].transform("size")
        i = r.groupby("item_id")["user_id"].transform("size")
        keep = (u >= min_count) & (i >= min_count)
        if keep.all():
            return r
        r = r[keep]


def convert(books: pd.DataFrame, ratings: pd.DataFrame, min_count: int = 5,
            seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    r = ratings.rename(columns={"User-ID": "user_id", "ISBN": "item_id", "Book-Rating": "rating"})
    r = r[r["rating"] > 0]
    r = r[r["item_id"].isin(set(books["ISBN"]))]
    r = _k_core(r, min_count).copy()
    r["rating"] = r["rating"] / 2.0
    r["timestamp"] = np.random.default_rng(seed).permutation(len(r))

    b = books[books["ISBN"].isin(set(r["item_id"]))]
    year = pd.to_numeric(b["Year-Of-Publication"], errors="coerce")
    items = pd.DataFrame({
        "item_id": b["ISBN"].to_numpy(),
        "title": b["Book-Title"].to_numpy(),
        "genres": b["Book-Author"].fillna("Unknown").astype(str).str.replace("|", "/", regex=False).to_numpy(),
        "year": year.where((year > 1800) & (year <= 2025)).to_numpy(),
        "image_url": ("https://covers.openlibrary.org/b/isbn/" + b["ISBN"] + "-M.jpg?default=false").to_numpy(),
    })
    return items.reset_index(drop=True), r[["user_id", "item_id", "rating", "timestamp"]].reset_index(drop=True)


def download(min_count: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("Встановіть kagglehub: pip install kagglehub") from exc
    _load_env_file()
    path = kagglehub.dataset_download(SLUG)
    books = pd.read_csv(os.path.join(path, "Books.csv"), dtype=str, low_memory=False)
    ratings = pd.read_csv(os.path.join(path, "Ratings.csv"), dtype={"User-ID": str, "ISBN": str})
    return convert(books, ratings, min_count)
