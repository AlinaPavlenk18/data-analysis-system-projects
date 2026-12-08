"""
Serving: personalized recommendations (3 strategies), cold-start for a new
user from a few liked items, and item-to-item similarity via FAISS.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ml.features import FEATURE_COLS, generate_candidates, make_features, user_profiles
from ml.train import Artifacts


def _item_info(art: Artifacts, idx: np.ndarray) -> pd.DataFrame:
    ids = art.emb.item_ids[idx]
    info = art.items.set_index("item_id").reindex(ids)
    return pd.DataFrame({
        "item_id": ids,
        "title": info["title"].to_numpy(),
        "genres": info["genres"].to_numpy(),
        "year": info["year"].to_numpy(),
        "image_url": info["image_url"].to_numpy() if "image_url" in info else None,
    })


def _explain(row: pd.Series) -> str:
    parts = []
    if row["genre_affinity"] >= 0.25:
        parts.append("збігається з улюбленими жанрами")
    if row["from_faiss"] and row["faiss_rank"] < 20:
        parts.append("схожим користувачам сподобалось")
    if row["item_avg_rating"] >= 4.0:
        parts.append("високий середній рейтинг")
    if not row["from_faiss"]:
        parts.append("популярне зараз")
    return ", ".join(parts) or "колаборативна схожість"


def _rank(art: Artifacts, vector: np.ndarray, stats: pd.DataFrame, seen: np.ndarray,
          k: int, strategy: str) -> List[Dict[str, Any]]:
    s = art.settings
    ctx, emb = art.ctx, art.emb
    if strategy == "popularity":
        pool = ctx.popular_order[: k + len(seen) + 10]
        top = pool[~np.isin(pool, seen)][:k]
        out = _item_info(art, top)
        out["score"] = ctx.item_log_pop[top]
        out["reason"] = "одне з найпопулярніших"
        return out.replace({np.nan: None}).to_dict(orient="records")

    cands = generate_candidates(emb, ctx, vector[None, :], [seen], s["candidate_k"], s["n_popular"])
    feats = make_features(vector[None, :], stats, cands, emb, ctx, s["candidate_k"])
    feats["score"] = feats["svd_score"] if strategy == "svd" else art.ranker.predict(feats[FEATURE_COLS])
    feats = feats.sort_values("score", ascending=False).head(k).reset_index(drop=True)
    out = _item_info(art, feats["item_idx"].to_numpy())
    out["score"] = feats["score"].to_numpy()
    out["genre_affinity"] = feats["genre_affinity"].to_numpy()
    out["reason"] = feats.apply(_explain, axis=1).to_numpy()
    return out.replace({np.nan: None}).to_dict(orient="records")


def recommend_for_user(art: Artifacts, user_id: str, k: int = 10, strategy: str = "hybrid"):
    emb = art.emb
    if user_id not in emb.user_index:
        raise KeyError(user_id)
    u = emb.user_index[user_id]
    stats = art.ctx.user_stats.iloc[[u]].reset_index(drop=True)
    return _rank(art, emb.user_emb[u], stats, emb.seen[u], k, strategy)


def recommend_cold_start(art: Artifacts, item_ids: List[str], ratings: List[float],
                         k: int = 10, strategy: str = "hybrid"):
    """New user: fold-in embedding from a handful of rated items."""
    emb, ctx = art.emb, art.ctx
    known = [(i, r) for i, r in zip(item_ids, ratings) if i in emb.item_index]
    if not known:
        raise ValueError("Жоден з обраних товарів не відомий моделі.")
    ids, rs = zip(*known)
    vector = emb.fold_in(list(ids), list(rs))
    history = pd.DataFrame({"user_id": "__new__", "item_id": ids, "rating": rs})
    stats = user_profiles(history, emb, ctx.item_genre, ctx.item_year, user_index={"__new__": 0})
    seen = np.array([emb.item_index[i] for i in ids])
    return _rank(art, vector, stats, seen, k, strategy)


def similar_items(art: Artifacts, item_id: str, k: int = 10, min_ratings: int = 10):
    # Items with a handful of ratings have noisy vectors whose cosine can be
    # spuriously high -> over-fetch from FAISS and keep sufficiently rated ones.
    counts = np.expm1(art.ctx.item_log_pop)
    min_ratings = min(min_ratings, int(np.median(counts[counts > 0])) if (counts > 0).any() else 0)
    pairs = art.emb.similar_items(item_id, k * 30)
    pairs = [(i, s) for i, s in pairs if counts[art.emb.item_index[i]] >= min_ratings][:k]
    if not pairs:
        return []
    idx = np.array([art.emb.item_index[i] for i, _ in pairs])
    out = _item_info(art, idx)
    out["similarity"] = [s for _, s in pairs]
    out["n_ratings"] = np.expm1(art.ctx.item_log_pop[idx]).round().astype(int)
    return out.replace({np.nan: None}).to_dict(orient="records")


def user_history(art: Artifacts, inter: pd.DataFrame, user_id: str, n: int = 30):
    h = inter[inter["user_id"] == user_id].sort_values("timestamp", ascending=False).head(n)
    info = art.items.set_index("item_id")
    h = h.assign(
        title=h["item_id"].map(info["title"]),
        genres=h["item_id"].map(info["genres"]),
        year=h["item_id"].map(info["year"]),
        image_url=h["item_id"].map(info["image_url"]) if "image_url" in info else None,
    )
    u = art.emb.user_index.get(user_id)
    profile = []
    if u is not None:
        prof = art.ctx.user_stats.iloc[u]["genre_profile"].toarray().ravel()
        order = np.argsort(-prof)[:6]
        profile = [{"genre": art.ctx.genres[j], "share": float(prof[j])} for j in order if prof[j] > 0]
    return {
        "items": h[["item_id", "title", "genres", "year", "image_url", "rating", "timestamp"]].replace({np.nan: None}).to_dict(orient="records"),
        "n_total": int((inter["user_id"] == user_id).sum()),
        "genre_profile": profile,
    }


def embedding_map(art: Artifacts, max_points: int = 2000, seed: int = 0):
    """2-D PCA projection of item embeddings coloured by primary genre."""
    from sklearn.decomposition import PCA

    emb = art.emb
    n = len(emb.item_ids)
    # prefer items with enough ratings so the map is not dominated by noise
    order = np.argsort(-art.ctx.item_log_pop)[: max(max_points * 2, 1)]
    rng = np.random.default_rng(seed)
    idx = rng.choice(order, size=min(max_points, len(order), n), replace=False)
    vecs = emb.item_emb[idx]
    xy = PCA(n_components=2, random_state=seed).fit_transform(vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9))
    info = _item_info(art, idx)
    return [
        {"x": float(x), "y": float(y), "title": t, "genre": str(g).split("|")[0],
         "n_ratings": int(round(np.expm1(art.ctx.item_log_pop[i])))}
        for (x, y), t, g, i in zip(xy, info["title"], info["genres"], idx)
    ]
