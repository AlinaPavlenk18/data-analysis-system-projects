"""
data.generate_data

Synthetic MovieLens-like dataset for the recommendation POC.
Interactions are sampled from hidden user/item "taste" factors plus item
popularity, so collaborative filtering has real signal to recover.

Outputs two CSVs:
    items.csv         item_id, title, genres ("Drama|Comedy"), year
    interactions.csv  user_id, item_id, rating (0.5..5.0), timestamp

Usage:
    python data/generate_data.py --users 2000 --items 1200
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
import pandas as pd

GENRES = [
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary",
    "Drama", "Fantasy", "Horror", "Mystery", "Romance", "Sci-Fi", "Thriller", "Western",
]

_ADJ = ["Silent", "Last", "Hidden", "Broken", "Golden", "Dark", "Lost", "Endless",
        "Crimson", "Frozen", "Wild", "Secret", "Electric", "Distant", "Burning"]
_NOUN = ["River", "Empire", "Garden", "Signal", "Horizon", "Machine", "Kingdom",
         "Shadow", "Promise", "Voyage", "Code", "Island", "Station", "Echo", "Heart"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def generate(n_users: int = 2000, n_items: int = 1200, seed: int = 42,
             mean_interactions: int = 40) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_genres = len(GENRES)

    # Items: 1-3 genres each, release year, latent popularity
    item_genres = np.zeros((n_items, n_genres))
    genre_strings = []
    for i in range(n_items):
        k = rng.choice([1, 2, 3], p=[0.35, 0.45, 0.2])
        g = rng.choice(n_genres, size=k, replace=False)
        item_genres[i, g] = 1.0
        genre_strings.append("|".join(GENRES[j] for j in sorted(g)))
    years = rng.integers(1960, 2025, size=n_items)
    popularity = rng.pareto(1.2, size=n_items) + 0.05  # long tail
    quality = rng.normal(0, 0.6, size=n_items)

    titles = [
        f"{rng.choice(_ADJ)} {rng.choice(_NOUN)}" + (f" {rng.integers(2, 4)}" if rng.random() < 0.1 else "")
        for _ in range(n_items)
    ]
    items = pd.DataFrame({
        "item_id": np.arange(1, n_items + 1),
        "title": [f"{t} ({y})" for t, y in zip(titles, years)],
        "genres": genre_strings,
        "year": years,
    })

    # Users: preference over genres (Dirichlet -> few favourite genres) + bias
    user_pref = rng.dirichlet(np.full(n_genres, 0.3), size=n_users)
    user_bias = rng.normal(0, 0.4, size=n_users)
    activity = np.clip(rng.lognormal(np.log(mean_interactions), 0.7, size=n_users), 6, n_items // 3).astype(int)

    affinity = user_pref @ item_genres.T  # (users, items)
    rows = []
    t0 = 1_500_000_000
    for u in range(n_users):
        logits = 4.0 * affinity[u] + np.log(popularity)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        chosen = rng.choice(n_items, size=activity[u], replace=False, p=p)
        raw = 3.0 + 2.2 * affinity[u, chosen] / max(affinity[u].max(), 1e-9) + quality[chosen] \
            + user_bias[u] + rng.normal(0, 0.6, size=len(chosen)) - 0.6
        ratings = np.clip(np.round(raw * 2) / 2, 0.5, 5.0)
        ts = np.sort(t0 + rng.integers(0, 3 * 365 * 86400, size=len(chosen)))
        rows.append(pd.DataFrame({
            "user_id": u + 1,
            "item_id": chosen + 1,
            "rating": ratings,
            "timestamp": ts,
        }))
    interactions = pd.concat(rows, ignore_index=True)
    return items, interactions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=2000)
    ap.add_argument("--items", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    items, inter = generate(args.users, args.items, args.seed)
    items.to_csv(os.path.join(BASE_DIR, "items.csv"), index=False)
    inter.to_csv(os.path.join(BASE_DIR, "interactions.csv"), index=False)
    print(f"items: {len(items)}, interactions: {len(inter)}")


if __name__ == "__main__":
    main()
