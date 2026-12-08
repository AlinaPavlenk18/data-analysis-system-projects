"""
Cleaning and temporal train/test split for interaction data.

Split is *per user by time*: the latest `test_ratio` share of each user's
interactions goes to test. This mimics production ("predict what the user
will watch next") and avoids leaking the future into training.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

REQUIRED_INTERACTION_COLS = ["user_id", "item_id", "rating"]


def prepare_frames(items: pd.DataFrame | None, inter: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Validate/normalize uploaded frames into the canonical schema."""
    inter = inter.rename(columns={c: c.strip() for c in inter.columns})
    alias = {"userId": "user_id", "movieId": "item_id", "itemId": "item_id", "User-ID": "user_id",
             "ISBN": "item_id", "Book-Rating": "rating", "Rating": "rating"}
    inter = inter.rename(columns={k: v for k, v in alias.items() if k in inter.columns})
    missing = [c for c in REQUIRED_INTERACTION_COLS if c not in inter.columns]
    if missing:
        raise ValueError(f"У файлі взаємодій бракує колонок: {missing}. Потрібні: user_id, item_id, rating [, timestamp]")

    inter = inter.dropna(subset=REQUIRED_INTERACTION_COLS).copy()
    inter["user_id"] = inter["user_id"].astype(str)
    inter["item_id"] = inter["item_id"].astype(str)
    inter["rating"] = pd.to_numeric(inter["rating"], errors="coerce")
    inter = inter.dropna(subset=["rating"])
    if "timestamp" not in inter.columns:
        inter["timestamp"] = np.arange(len(inter))
    inter = inter.drop_duplicates(subset=["user_id", "item_id"], keep="last")

    if items is None or len(items) == 0:
        items = pd.DataFrame({"item_id": inter["item_id"].unique()})
    else:
        items = items.rename(columns={k: v for k, v in alias.items() if k in items.columns}).copy()
        if "item_id" not in items.columns:
            raise ValueError("У файлі товарів бракує колонки item_id")
        items["item_id"] = items["item_id"].astype(str)
        items = items.drop_duplicates("item_id")
    if "title" not in items.columns:
        items["title"] = "Item " + items["item_id"]
    if "genres" not in items.columns:
        items["genres"] = "Unknown"
    if "year" not in items.columns:
        items["year"] = np.nan
    items["genres"] = items["genres"].fillna("Unknown").astype(str)
    items["year"] = pd.to_numeric(items["year"], errors="coerce")
    if "image_url" not in items.columns:
        items["image_url"] = None

    known = set(items["item_id"])
    inter = inter[inter["item_id"].isin(known)]
    items = items[items["item_id"].isin(set(inter["item_id"]))]
    return items[["item_id", "title", "genres", "year", "image_url"]].reset_index(drop=True), \
        inter[["user_id", "item_id", "rating", "timestamp"]].reset_index(drop=True)


def temporal_split(inter: pd.DataFrame, test_ratio: float = 0.2,
                   min_user_interactions: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Last `test_ratio` of each (sufficiently active) user's history -> test."""
    df = inter.sort_values(["user_id", "timestamp"], kind="mergesort")
    n = df.groupby("user_id")["item_id"].transform("size")
    pos = df.groupby("user_id").cumcount()
    n_test = np.maximum(1, np.floor(n * test_ratio)).astype(int)
    is_test = (n >= min_user_interactions) & (pos >= n - n_test)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
