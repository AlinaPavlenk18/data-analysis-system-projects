"""
Registry of real datasets offered in the UI (section 12.2 of the course program).
Each preset declares its domain so the frontend can use the right wording
(movies vs books, genres vs author).
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd

from data import load_books, load_movielens

DOMAINS = {
    "movies": {"item": "фільм", "items": "фільми", "category": "жанри"},
    "books": {"item": "книга", "items": "книги", "category": "автор"},
    "generic": {"item": "товар", "items": "товари", "category": "категорії"},
}

DATASET_PRESETS = [
    {**p, "domain": "movies", "source": "GroupLens", "link": "https://grouplens.org/datasets/movielens/"}
    for p in load_movielens.MOVIELENS_PRESETS
] + [
    {
        "id": "book-crossing",
        "label": "Book-Crossing (Book Recommendation)",
        "desc": "Kaggle · 1.15M оцінок, з них 433k явних. Після фільтру k-core (≥5 оцінок): ~6.9k читачів, ~9.1k книг, 115k оцінок. "
                "Шкала 1–10 → 0.5–5, «жанр» = автор, обкладинки з Open Library. Потрібні Kaggle credentials.",
        "domain": "books",
        "source": "Kaggle",
        "link": "https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset",
    },
]


def load_preset(preset_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    preset = next((p for p in DATASET_PRESETS if p["id"] == preset_id), None)
    if preset is None:
        raise ValueError(f"Unknown preset '{preset_id}'")
    if preset["domain"] == "books":
        items, inter = load_books.download()
    else:
        items, inter = load_movielens.download(preset_id)
    return items, inter, preset["domain"]
