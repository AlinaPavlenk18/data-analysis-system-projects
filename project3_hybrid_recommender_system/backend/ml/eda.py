"""
Exploratory analysis specific to recommendation data: sparsity, rating
distribution, long tail of item popularity, user activity, genres, timeline.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def overview(items: pd.DataFrame, inter: pd.DataFrame) -> Dict[str, Any]:
    n_users = inter["user_id"].nunique()
    n_items = inter["item_id"].nunique()
    n = len(inter)
    per_user = inter.groupby("user_id").size()
    per_item = inter.groupby("item_id").size()
    return {
        "n_users": int(n_users),
        "n_items": int(n_items),
        "n_catalog": int(len(items)),
        "n_interactions": int(n),
        "sparsity": float(1 - n / max(n_users * n_items, 1)),
        "mean_rating": float(inter["rating"].mean()),
        "median_per_user": float(per_user.median()),
        "median_per_item": float(per_item.median()),
        "cold_items_share": float((per_item < 5).mean()),
        "cold_users_share": float((per_user < 20).mean()),
    }


def rating_distribution(inter: pd.DataFrame):
    vc = inter["rating"].value_counts().sort_index()
    return {"ratings": [float(x) for x in vc.index], "counts": [int(x) for x in vc.values]}


def long_tail(inter: pd.DataFrame, points: int = 200):
    counts = inter.groupby("item_id").size().sort_values(ascending=False).to_numpy()
    cum = np.cumsum(counts) / counts.sum()
    idx = np.unique(np.linspace(0, len(counts) - 1, min(points, len(counts))).astype(int))
    top20 = int(np.ceil(len(counts) * 0.2))
    return {
        "item_rank_pct": [float((i + 1) / len(counts) * 100) for i in idx],
        "count": [int(counts[i]) for i in idx],
        "cum_share": [float(cum[i] * 100) for i in idx],
        "top20_share": float(cum[top20 - 1] * 100),
    }


def user_activity(inter: pd.DataFrame):
    per_user = inter.groupby("user_id").size()
    edges = np.unique(np.logspace(0, np.log10(per_user.max() + 1), 25).astype(int))
    hist, _ = np.histogram(per_user, bins=edges)
    return {
        "bins": [f"{a}–{b - 1}" for a, b in zip(edges[:-1], edges[1:])],
        "counts": [int(x) for x in hist],
        "quantiles": {q: float(per_user.quantile(q / 100)) for q in (25, 50, 75, 90, 99)},
    }


def genres(items: pd.DataFrame, inter: pd.DataFrame):
    m = inter.merge(items[["item_id", "genres"]], on="item_id")
    m = m.assign(genre=m["genres"].str.split("|")).explode("genre")
    g = m.groupby("genre").agg(n_interactions=("rating", "size"), mean_rating=("rating", "mean"))
    n_items = items.assign(genre=items["genres"].str.split("|")).explode("genre").groupby("genre").size()
    g["n_items"] = n_items.reindex(g.index).fillna(0).astype(int)
    g = g.sort_values("n_interactions", ascending=False).reset_index()
    return g.to_dict(orient="records")


def timeline(inter: pd.DataFrame):
    ts = inter["timestamp"]
    if ts.max() < 10 ** 8:  # synthetic ordinal timestamps -> no real dates
        return {"periods": [], "counts": []}
    month = pd.to_datetime(ts, unit="s").dt.to_period("M")
    vc = month.value_counts().sort_index()
    return {"periods": [str(p) for p in vc.index], "counts": [int(x) for x in vc.values]}


def top_items(items: pd.DataFrame, inter: pd.DataFrame, n: int = 15):
    g = inter.groupby("item_id").agg(n_ratings=("rating", "size"), mean_rating=("rating", "mean")).reset_index()
    g = g.merge(items[["item_id", "title", "genres"]], on="item_id")
    return g.sort_values("n_ratings", ascending=False).head(n).replace({np.nan: None}).to_dict(orient="records")
