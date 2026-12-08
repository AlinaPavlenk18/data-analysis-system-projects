"""
Stage 2 of the hybrid recommender: candidate generation + ranking features.

Candidates = FAISS top-K by SVD score ∪ globally popular unseen items.
Each (user, candidate) pair gets a feature row used by LGBMRanker:
collaborative score, retrieval rank, item popularity/quality, user activity,
genre affinity between the user's history and the item, and year distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

from ml.embeddings import EmbeddingModel

FEATURE_COLS = [
    "svd_score",
    "faiss_rank",
    "from_faiss",
    "item_log_pop",
    "item_avg_rating",
    "item_year",
    "user_log_activity",
    "user_avg_rating",
    "genre_affinity",
    "year_distance",
]

FEATURE_LABELS = {
    "svd_score": "SVD-скор (колаборативна схожість)",
    "faiss_rank": "Позиція у FAISS-видачі",
    "from_faiss": "Кандидат від FAISS (а не з популярних)",
    "item_log_pop": "Популярність товару (log)",
    "item_avg_rating": "Середня оцінка товару",
    "item_year": "Рік випуску",
    "user_log_activity": "Активність користувача (log)",
    "user_avg_rating": "Середня оцінка користувача",
    "genre_affinity": "Збіг жанрів з історією",
    "year_distance": "Відстань від «улюблених» років",
}


@dataclass
class Context:
    """Statistics computed from the *history* (never from the evaluated future)."""
    genres: List[str]
    item_genre: csr_matrix          # (n_items, n_genres) row-normalized multi-hot, sparse
    item_log_pop: np.ndarray
    item_avg_rating: np.ndarray
    item_year: np.ndarray
    popular_order: np.ndarray       # item indices sorted by popularity desc
    user_stats: pd.DataFrame        # index = user index in EmbeddingModel


def _genre_matrix(items: pd.DataFrame, emb: EmbeddingModel):
    genres_per_item = items.set_index("item_id")["genres"].reindex(emb.item_ids).fillna("Unknown").str.split("|")
    genres = sorted({g for gs in genres_per_item for g in gs})
    gidx = {g: j for j, g in enumerate(genres)}
    # sparse: book "genres" are authors -> thousands of columns
    rows = np.repeat(np.arange(len(genres_per_item)), [len(gs) for gs in genres_per_item])
    cols = [gidx[g] for gs in genres_per_item for g in gs]
    vals = np.concatenate([np.full(len(gs), 1.0 / len(gs), dtype="float32") for gs in genres_per_item])
    M = csr_matrix((vals, (rows, cols)), shape=(len(genres_per_item), len(genres)))
    M.sum_duplicates()
    return genres, M


def user_profiles(history: pd.DataFrame, emb: EmbeddingModel, item_genre: csr_matrix,
                  item_year: np.ndarray, user_index: Optional[Dict[str, int]] = None) -> pd.DataFrame:
    user_index = user_index or emb.user_index
    h = history[history["user_id"].isin(user_index.keys())]
    uidx = h["user_id"].map(user_index).to_numpy()
    iidx = h["item_id"].map(emb.item_index).to_numpy()
    n_users = max(user_index.values()) + 1 if user_index else 0

    counts = np.bincount(uidx, minlength=n_users).astype("float32")
    sums = np.bincount(uidx, weights=h["rating"].to_numpy(), minlength=n_users)
    # genre profile weighted by how much the user liked the item (centered rating)
    weights = np.clip(h["rating"].to_numpy() - 2.5, 0.1, None).astype("float32")
    W = csr_matrix((weights, (uidx, iidx)), shape=(n_users, item_genre.shape[0]))
    prof = (W @ item_genre).tocsr()
    prof = (diags(1.0 / np.maximum(np.asarray(prof.sum(1)).ravel(), 1e-9)) @ prof).tocsr()

    years = item_year[iidx]
    ok = ~np.isnan(years)
    ysum = np.bincount(uidx[ok], weights=years[ok], minlength=n_users)
    ycnt = np.bincount(uidx[ok], minlength=n_users)
    mean_year = np.where(ycnt > 0, ysum / np.maximum(ycnt, 1), np.nan)

    return pd.DataFrame({
        "user_log_activity": np.log1p(counts),
        "user_avg_rating": np.where(counts > 0, sums / np.maximum(counts, 1), np.nan),
        "user_mean_year": mean_year,
        "genre_profile": [prof[u] for u in range(n_users)],  # sparse 1 x n_genres rows
    })


def build_context(history: pd.DataFrame, items: pd.DataFrame, emb: EmbeddingModel) -> Context:
    genres, M = _genre_matrix(items, emb)
    iidx = history["item_id"].map(emb.item_index).to_numpy()
    n_items = len(emb.item_ids)
    cnt = np.bincount(iidx, minlength=n_items).astype("float32")
    rsum = np.bincount(iidx, weights=history["rating"].to_numpy(), minlength=n_items)
    global_mean = float(history["rating"].mean())
    # Bayesian-smoothed average so items with 1 rating don't dominate
    avg = (rsum + 10 * global_mean) / (cnt + 10)
    year = items.set_index("item_id")["year"].reindex(emb.item_ids).to_numpy(dtype="float64")
    return Context(
        genres=genres,
        item_genre=M,
        item_log_pop=np.log1p(cnt),
        item_avg_rating=avg,
        item_year=year,
        popular_order=np.argsort(-cnt, kind="mergesort"),
        user_stats=user_profiles(history, emb, M, year),
    )


def generate_candidates(emb: EmbeddingModel, ctx: Context, user_vectors: np.ndarray,
                        seen_lists: List[np.ndarray], k: int = 100, n_popular: int = 20) -> List[np.ndarray]:
    faiss_lists = emb.search(user_vectors, seen_lists, k)
    out = []
    top_pop = ctx.popular_order[: n_popular + 500]
    for cands, seen in zip(faiss_lists, seen_lists):
        pop = top_pop[~np.isin(top_pop, seen)][:n_popular]
        extra = pop[~np.isin(pop, cands)]
        out.append(np.concatenate([cands, extra]).astype(int))
    return out


def make_features(user_vectors: np.ndarray, user_stats: pd.DataFrame, cand_lists: List[np.ndarray],
                  emb: EmbeddingModel, ctx: Context, faiss_k: int) -> pd.DataFrame:
    """One row per (user_row, candidate). `user_stats` rows align with `user_vectors`."""
    lens = np.array([len(c) for c in cand_lists])
    urow = np.repeat(np.arange(len(cand_lists)), lens)
    iidx = np.concatenate(cand_lists) if len(cand_lists) else np.array([], dtype=int)
    rank = np.concatenate([np.arange(n) for n in lens]) if len(lens) else np.array([])

    svd = (user_vectors[urow] * emb.item_emb[iidx]).sum(1)
    # share of the user's taste profile that falls into the item's genres (sparse matvec per user)
    profiles = user_stats["genre_profile"].to_numpy()
    genre_aff = np.concatenate([
        np.asarray(((ctx.item_genre[c] > 0).astype("float32") @ profiles[r].T).todense()).ravel()
        for r, c in enumerate(cand_lists)
    ]) if len(cand_lists) else np.array([])
    from_faiss = rank < faiss_k
    item_year = ctx.item_year[iidx]

    return pd.DataFrame({
        "row": urow,
        "item_idx": iidx,
        "svd_score": svd,
        "faiss_rank": np.where(from_faiss, rank, faiss_k + 1),
        "from_faiss": from_faiss.astype(int),
        "item_log_pop": ctx.item_log_pop[iidx],
        "item_avg_rating": ctx.item_avg_rating[iidx],
        "item_year": item_year,
        "user_log_activity": user_stats["user_log_activity"].to_numpy()[urow],
        "user_avg_rating": user_stats["user_avg_rating"].to_numpy()[urow],
        "genre_affinity": genre_aff,
        "year_distance": np.abs(item_year - user_stats["user_mean_year"].to_numpy()[urow]),
    })
