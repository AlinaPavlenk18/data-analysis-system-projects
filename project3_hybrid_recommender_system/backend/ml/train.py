"""
Training and offline evaluation of the hybrid recommender.

Pipeline (only runs when called from POST /api/train):
    1. Temporal split per user: train (past) / test (future).
    2. Ranker training: train is split again into base / label.
       SVD+FAISS fitted on base produce candidates; the label period tells
       which candidates the user really interacted with -> LGBMRanker
       (lambdarank) learns to reorder candidates. Groups (qid) = users.
    3. Evaluation: SVD+FAISS refitted on the full train, candidates for test
       users are ranked by three strategies and compared at K:
         popularity baseline · SVD/FAISS only · hybrid (FAISS + LGBMRanker).
    4. Serving artifacts are refitted on all interactions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRanker

from ml.embeddings import EmbeddingModel
from ml.features import (
    FEATURE_COLS,
    FEATURE_LABELS,
    Context,
    build_context,
    generate_candidates,
    make_features,
)
from ml.preprocessing import temporal_split

STRATEGIES = ["popularity", "svd", "hybrid"]
STRATEGY_LABELS = {
    "popularity": "Популярне (бейзлайн)",
    "svd": "SVD + FAISS",
    "hybrid": "Гібрид: FAISS + LGBMRanker",
}
K_CURVE = [1, 3, 5, 10, 20, 50]


@dataclass
class Artifacts:
    """Everything needed to serve recommendations."""
    emb: EmbeddingModel
    ctx: Context
    ranker: LGBMRanker
    items: pd.DataFrame
    settings: Dict[str, Any]


@dataclass
class TrainResult:
    artifacts: Artifacts
    metrics: Dict[str, Dict[str, float]]
    k_curve: Dict[str, List[Dict[str, float]]]
    segments: List[Dict[str, Any]]
    candidate_recall: float
    feature_importance: List[Dict[str, Any]]
    quality: Dict[str, Any]
    info: Dict[str, Any] = field(default_factory=dict)


def ranking_metrics(recs: List[np.ndarray], relevant: List[set], k: int, n_items: int) -> Dict[str, float]:
    prec, rec, ndcg, hit, ap = [], [], [], [], []
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    recommended = set()
    for r, rel in zip(recs, relevant):
        top = list(r[:k])
        recommended.update(top)
        hits = np.array([1.0 if x in rel else 0.0 for x in top])
        n_hit = hits.sum()
        prec.append(n_hit / k)
        rec.append(n_hit / len(rel))
        hit.append(float(n_hit > 0))
        dcg = float((hits * discounts[: len(hits)]).sum())
        idcg = float(discounts[: min(len(rel), k)].sum())
        ndcg.append(dcg / idcg if idcg > 0 else 0.0)
        cum = np.cumsum(hits)
        ap.append(float((cum / np.arange(1, len(hits) + 1) * hits).sum() / min(len(rel), k)) if len(hits) else 0.0)
    return {
        "precision": float(np.mean(prec)),
        "recall": float(np.mean(rec)),
        "ndcg": float(np.mean(ndcg)),
        "hit_rate": float(np.mean(hit)),
        "map": float(np.mean(ap)),
        "coverage": len(recommended) / max(n_items, 1),
    }


def assess_quality(metrics: Dict[str, Dict[str, float]], candidate_recall: float, k: int) -> Dict[str, Any]:
    h, s, p = metrics["hybrid"], metrics["svd"], metrics["popularity"]
    reasons: List[str] = []
    score = 0

    uplift_pop = (h["ndcg"] / p["ndcg"] - 1) * 100 if p["ndcg"] > 0 else 0.0
    uplift_svd = (h["ndcg"] / s["ndcg"] - 1) * 100 if s["ndcg"] > 0 else 0.0
    if uplift_pop >= 30:
        score += 3
        reasons.append(f"NDCG@{k} гібрида на {uplift_pop:.0f}% вищий за популярний бейзлайн — персоналізація працює.")
    elif uplift_pop > 0:
        score += 1
        reasons.append(f"NDCG@{k} гібрида лише на {uplift_pop:.0f}% вищий за популярне — персоналізація слабка.")
    else:
        reasons.append(f"Гібрид не перевершує популярний бейзлайн (NDCG@{k} {uplift_pop:+.0f}%).")

    if uplift_svd >= 5:
        score += 2
        reasons.append(f"LGBMRanker покращує чисту SVD-видачу на {uplift_svd:.0f}% — ранжувальник додає цінність.")
    elif uplift_svd > -2:
        score += 1
        reasons.append(f"LGBMRanker майже не змінює якість SVD ({uplift_svd:+.0f}%).")
    else:
        reasons.append(f"LGBMRanker погіршує SVD-видачу ({uplift_svd:+.0f}%) — перевірте параметри.")

    if h["hit_rate"] >= 0.5:
        score += 2
        reasons.append(f"{h['hit_rate'] * 100:.0f}% користувачів отримують ≥1 влучну рекомендацію в топ-{k}.")
    elif h["hit_rate"] >= 0.25:
        score += 1
        reasons.append(f"Hit rate {h['hit_rate'] * 100:.0f}% — посередньо.")
    else:
        reasons.append(f"Hit rate лише {h['hit_rate'] * 100:.0f}%.")

    reasons.append(
        f"Recall кандидатів {candidate_recall * 100:.0f}% — це стеля для ранжувальника: "
        f"релевантні товари, яких FAISS не повернув, LGBMRanker знайти не може."
    )
    if h["coverage"] < p["coverage"] * 2:
        reasons.append(f"Покриття каталогу {h['coverage'] * 100:.1f}% — рекомендації зосереджені на вузькому наборі.")
    else:
        reasons.append(f"Покриття каталогу {h['coverage'] * 100:.1f}% (бейзлайн — {p['coverage'] * 100:.1f}%).")

    level = "excellent" if score >= 6 else "good" if score >= 4 else "fair" if score >= 2 else "poor"
    labels = {"excellent": "Відмінна", "good": "Добра", "fair": "Задовільна", "poor": "Слабка"}
    return {"level": level, "label": labels[level], "score": score, "reasons": reasons}


def _users_with_relevant(future: pd.DataFrame, emb: EmbeddingModel, threshold: float,
                         max_users: Optional[int], rng: np.random.Generator):
    rel = future[(future["rating"] >= threshold) & future["user_id"].isin(emb.user_index.keys())
                 & future["item_id"].isin(emb.item_index.keys())]
    users = rel["user_id"].unique()
    if max_users and len(users) > max_users:
        users = rng.choice(users, size=max_users, replace=False)
    return users, rel


def _rank_candidates(emb, ctx, users, k, n_popular):
    uidx = np.array([emb.user_index[u] for u in users])
    vectors = emb.user_emb[uidx]
    seen = [emb.seen[i] for i in uidx]
    cands = generate_candidates(emb, ctx, vectors, seen, k, n_popular)
    feats = make_features(vectors, ctx.user_stats.iloc[uidx].reset_index(drop=True), cands, emb, ctx, k)
    return uidx, seen, cands, feats


def _fit_ranker(feats: pd.DataFrame, labels: np.ndarray, params: Dict[str, Any], random_state: int) -> LGBMRanker:
    df = feats.assign(label=labels)
    has_pos = df.groupby("row")["label"].transform("max") > 0
    df = df[has_pos].sort_values("row", kind="mergesort")
    if df.empty:
        raise ValueError("Немає позитивних прикладів для ранжувальника — збільшіть candidate_k або датасет.")
    groups = df.groupby("row", sort=False).size().to_numpy()
    # strong regularization: only a few hundred query groups on small datasets
    defaults = dict(objective="lambdarank", n_estimators=150, learning_rate=0.05, num_leaves=7,
                    min_child_samples=200, reg_lambda=5.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                    random_state=random_state, verbose=-1)
    defaults.update(params or {})
    ranker = LGBMRanker(**defaults)
    ranker.fit(df[FEATURE_COLS], df["label"], group=groups)
    return ranker


def _graded_labels(feats: pd.DataFrame, users: np.ndarray, emb: EmbeddingModel,
                   future: pd.DataFrame, threshold: float) -> np.ndarray:
    """0 = not interacted, 1 = interacted but disliked, 2 = liked (rating >= threshold)."""
    f = future[future["user_id"].isin(set(users))]
    row_of_user = {u: r for r, u in enumerate(users)}
    key = f["user_id"].map(row_of_user).to_numpy().astype(np.int64) * 10_000_000 + \
        f["item_id"].map(emb.item_index).to_numpy().astype(np.int64)
    grade = pd.Series(np.where(f["rating"].to_numpy() >= threshold, 2, 1), index=key)
    grade = grade[~grade.index.duplicated()]
    fkey = feats["row"].to_numpy().astype(np.int64) * 10_000_000 + feats["item_idx"].to_numpy().astype(np.int64)
    return grade.reindex(fkey).fillna(0).to_numpy().astype(int)


def _ordered_lists(feats: pd.DataFrame, score_col: str, n_rows: int) -> List[np.ndarray]:
    srt = feats.sort_values(["row", score_col], ascending=[True, False], kind="mergesort")
    grouped = dict(tuple(srt.groupby("row")["item_idx"]))
    return [grouped[r].to_numpy() if r in grouped else np.array([], dtype=int) for r in range(n_rows)]


def train_recommender(
    items: pd.DataFrame,
    inter: pd.DataFrame,
    n_components: int = 32,
    candidate_k: int = 100,
    n_popular: int = 20,
    relevance_threshold: float = 4.0,
    test_ratio: float = 0.2,
    eval_k: int = 10,
    max_users: Optional[int] = 3000,
    ranker_params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
) -> TrainResult:
    t0 = time.time()
    rng = np.random.default_rng(random_state)
    all_items = items["item_id"].to_numpy()

    train, test = temporal_split(inter, test_ratio)
    if test.empty:
        raise ValueError("Тестова вибірка порожня: потрібні користувачі з ≥5 взаємодіями.")

    # 2. Ranker training on train = base | label
    base, label = temporal_split(train, test_ratio)
    emb_b = EmbeddingModel(n_components, random_state).fit(base, all_items)
    ctx_b = build_context(base, items, emb_b)
    users_b, _ = _users_with_relevant(label, emb_b, relevance_threshold, max_users, rng)
    _, _, _, feats_b = _rank_candidates(emb_b, ctx_b, users_b, candidate_k, n_popular)
    labels_b = _graded_labels(feats_b, users_b, emb_b, label, relevance_threshold)
    ranker = _fit_ranker(feats_b, labels_b, ranker_params or {}, random_state)
    t_ranker = time.time() - t0

    # 3. Evaluation on test
    emb = EmbeddingModel(n_components, random_state).fit(train, all_items)
    ctx = build_context(train, items, emb)
    users_t, rel_t = _users_with_relevant(test, emb, relevance_threshold, max_users, rng)
    if len(users_t) == 0:
        raise ValueError("У тесті немає релевантних взаємодій — зменште поріг релевантності.")
    uidx, seen, cands, feats = _rank_candidates(emb, ctx, users_t, candidate_k, n_popular)
    feats["hybrid"] = ranker.predict(feats[FEATURE_COLS])

    rel_map = rel_t.assign(i=rel_t["item_id"].map(emb.item_index)).groupby("user_id")["i"].apply(set).to_dict()
    relevant = [rel_map[u] for u in users_t]

    kmax = max(K_CURVE + [eval_k])
    pop_pool = ctx.popular_order[: kmax + 3000]
    lists = {
        "popularity": [pop_pool[~np.isin(pop_pool, s)][:kmax] for s in seen],
        "svd": _ordered_lists(feats, "svd_score", len(users_t)),
        "hybrid": _ordered_lists(feats, "hybrid", len(users_t)),
    }
    n_items = len(all_items)
    metrics = {s: ranking_metrics(lists[s], relevant, eval_k, n_items) for s in STRATEGIES}
    k_curve = {
        s: [{"k": k, **ranking_metrics(lists[s], relevant, k, n_items)} for k in K_CURVE]
        for s in STRATEGIES
    }
    candidate_recall = float(np.mean([len(set(c) & r) / len(r) for c, r in zip(cands, relevant)]))

    # metrics by user-activity segment (cold / regular / heavy)
    activity = np.array([len(s) for s in seen])
    bins = [(0, 20, "до 20 оцінок"), (20, 100, "20–100 оцінок"), (100, 10 ** 9, "100+ оцінок")]
    segments = []
    for lo, hi, name in bins:
        mask = (activity >= lo) & (activity < hi)
        if mask.sum() == 0:
            continue
        sel = np.where(mask)[0]
        row = {"segment": name, "n_users": int(mask.sum())}
        for s in STRATEGIES:
            m = ranking_metrics([lists[s][i] for i in sel], [relevant[i] for i in sel], eval_k, n_items)
            row[s] = m["ndcg"]
        segments.append(row)

    imp = ranker.booster_.feature_importance(importance_type="gain")
    imp = imp / max(imp.sum(), 1e-9)
    feature_importance = sorted(
        [{"feature": f, "label": FEATURE_LABELS[f], "importance": float(v)} for f, v in zip(FEATURE_COLS, imp)],
        key=lambda d: -d["importance"],
    )

    # 4. Serving artifacts on all data
    emb_full = EmbeddingModel(n_components, random_state).fit(inter, all_items)
    ctx_full = build_context(inter, items, emb_full)
    settings = dict(n_components=n_components, candidate_k=candidate_k, n_popular=n_popular,
                    relevance_threshold=relevance_threshold, test_ratio=test_ratio, eval_k=eval_k)

    return TrainResult(
        artifacts=Artifacts(emb_full, ctx_full, ranker, items, settings),
        metrics=metrics,
        k_curve=k_curve,
        segments=segments,
        candidate_recall=candidate_recall,
        feature_importance=feature_importance,
        quality=assess_quality(metrics, candidate_recall, eval_k),
        info={
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "n_eval_users": int(len(users_t)),
            "n_ranker_users": int(len(users_b)),
            "n_ranker_rows": int(len(feats_b)),
            "explained_variance": emb.explained_variance,
            "n_components": int(emb.item_emb.shape[1]),
            "index_backend": emb.backend,
            "ranker_seconds": round(t_ranker, 2),
            "train_seconds": round(time.time() - t0, 2),
            **settings,
        },
    )


def save_artifacts(art: Artifacts, path: str) -> None:
    joblib.dump(art, path)


def load_artifacts(path: str) -> Artifacts:
    return joblib.load(path)
