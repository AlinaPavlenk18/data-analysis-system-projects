"""
FastAPI backend for the Hybrid Recommendation System POC (Project 7).
Serves data/EDA/training/recommendation/analytics endpoints consumed by the
React frontend. No training happens implicitly - only in POST /api/train.
"""

from __future__ import annotations

import io
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from data.generate_data import generate
from data.datasets import DATASET_PRESETS, DOMAINS, load_preset
from ml import eda as eda_mod
from ml import recommend as rec_mod
from ml.embeddings import HAS_FAISS
from ml.preprocessing import prepare_frames
from ml.train import STRATEGIES, STRATEGY_LABELS, TrainResult, load_artifacts, save_artifacts, train_recommender

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ITEMS_PATH = os.path.join(DATA_DIR, "items.csv")
INTER_PATH = os.path.join(DATA_DIR, "interactions.csv")
META_PATH = os.path.join(DATA_DIR, "dataset_meta.json")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "recommender.joblib")
os.makedirs(MODEL_DIR, exist_ok=True)

app = FastAPI(title="Hybrid Recommendation System API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_state: Dict[str, Any] = {
    "items": None,
    "inter": None,
    "artifacts": None,
    "last_train_result": None,
    "dataset_source": None,  # "synthetic" | preset id | "custom"
    "domain": "generic",     # "movies" | "books" | "generic"
}


def _load_dataset():
    if _state["inter"] is None:
        if not (os.path.exists(ITEMS_PATH) and os.path.exists(INTER_PATH)):
            raise HTTPException(404, "Dataset not found. Generate synthetic data, load MovieLens, or upload CSV first.")
        items, inter = prepare_frames(pd.read_csv(ITEMS_PATH), pd.read_csv(INTER_PATH))
        _state["items"], _state["inter"] = items, inter
        meta = {}
        if os.path.exists(META_PATH):
            with open(META_PATH, encoding="utf-8") as f:
                meta = json.load(f)
        _state["dataset_source"] = meta.get("source", "saved")
        _state["domain"] = meta.get("domain", "generic")
    return _state["items"], _state["inter"]


def _set_active_dataset(items: pd.DataFrame, inter: pd.DataFrame, source: str, domain: str = "generic") -> None:
    """Swap the active dataset and invalidate the previously trained model."""
    os.makedirs(DATA_DIR, exist_ok=True)
    items.to_csv(ITEMS_PATH, index=False)
    inter.to_csv(INTER_PATH, index=False)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump({"source": source, "domain": domain}, f)
    _state.update(items=items, inter=inter, dataset_source=source, domain=domain,
                  artifacts=None, last_train_result=None)
    if os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)


def _require_model():
    if _state["artifacts"] is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(400, "No trained model available. Train a model first.")
        _state["artifacts"] = load_artifacts(MODEL_PATH)
    return _state["artifacts"]


def _dataset_info(source: str, **extra):
    items, inter = _state["items"], _state["inter"]
    domain = _state["domain"]
    return {"n_items": len(items), "n_users": int(inter["user_id"].nunique()),
            "n_interactions": len(inter), "source": source, "domain": domain,
            "labels": DOMAINS.get(domain, DOMAINS["generic"]), **extra}


class GenerateDataRequest(BaseModel):
    n_users: int = 2000
    n_items: int = 1200
    seed: int = 42


class LoadPresetRequest(BaseModel):
    preset: str = "ml-latest-small"


class TrainRequest(BaseModel):
    n_components: int = 32
    candidate_k: int = 100
    n_popular: int = 20
    relevance_threshold: float = 4.0
    test_ratio: float = 0.2
    eval_k: int = 10
    max_users: Optional[int] = 3000
    ranker_params: Dict[str, Any] = {}
    random_state: int = 42


class ColdStartRequest(BaseModel):
    item_ids: List[str]
    ratings: Optional[List[float]] = None
    k: int = 10
    strategy: str = "hybrid"


@app.post("/api/data/generate")
def api_generate_data(req: GenerateDataRequest):
    items, inter = prepare_frames(*generate(req.n_users, req.n_items, req.seed))
    _set_active_dataset(items, inter, "synthetic", "movies")
    return _dataset_info("synthetic")


@app.get("/api/data/presets")
def api_presets():
    """MovieLens + Book-Crossing datasets (section 12.2 of the course program)."""
    return {"presets": DATASET_PRESETS}


@app.post("/api/data/load-preset")
def api_load_preset(req: LoadPresetRequest = LoadPresetRequest()):
    try:
        raw_items, raw_inter, domain = load_preset(req.preset)
        items, inter = prepare_frames(raw_items, raw_inter)
    except Exception as exc:
        hint = " Перевірте Kaggle credentials (backend/.env або ~/.kaggle/kaggle.json)." if "book" in req.preset else ""
        raise HTTPException(502, f"Не вдалося завантажити «{req.preset}»: {exc}.{hint}") from exc
    _set_active_dataset(items, inter, req.preset, domain)
    return _dataset_info(req.preset, preset=req.preset)


@app.post("/api/data/upload")
async def api_upload(interactions: UploadFile = File(...), items: Optional[UploadFile] = File(None)):
    """Upload interactions CSV (user_id,item_id,rating[,timestamp]) + optional items CSV."""
    try:
        inter_df = pd.read_csv(io.BytesIO(await interactions.read()))
        items_df = pd.read_csv(io.BytesIO(await items.read())) if items is not None else None
        items_df, inter_df = prepare_frames(items_df, inter_df)
    except Exception as exc:
        raise HTTPException(400, f"Не вдалося прочитати CSV: {exc}") from exc
    _set_active_dataset(items_df, inter_df, "custom")
    return _dataset_info("custom")


@app.get("/api/data/source")
def api_data_source():
    try:
        _load_dataset()
    except HTTPException:
        return {"loaded": False, "source": None}
    return {"loaded": True, **_dataset_info(_state["dataset_source"])}


@app.get("/api/eda/overview")
def api_eda_overview():
    return eda_mod.overview(*_load_dataset())


@app.get("/api/eda/ratings")
def api_eda_ratings():
    return eda_mod.rating_distribution(_load_dataset()[1])


@app.get("/api/eda/long-tail")
def api_eda_long_tail():
    return eda_mod.long_tail(_load_dataset()[1])


@app.get("/api/eda/activity")
def api_eda_activity():
    return eda_mod.user_activity(_load_dataset()[1])


@app.get("/api/eda/genres")
def api_eda_genres():
    return {"rows": eda_mod.genres(*_load_dataset())}


@app.get("/api/eda/timeline")
def api_eda_timeline():
    return eda_mod.timeline(_load_dataset()[1])


@app.get("/api/eda/top-items")
def api_eda_top_items(n: int = 15):
    return {"rows": eda_mod.top_items(*_load_dataset(), n=n)}


def _train_payload(r: TrainResult) -> Dict[str, Any]:
    return {
        "metrics": r.metrics,
        "k_curve": r.k_curve,
        "segments": r.segments,
        "candidate_recall": r.candidate_recall,
        "feature_importance": r.feature_importance,
        "quality": r.quality,
        "info": r.info,
        "strategy_labels": STRATEGY_LABELS,
    }


@app.post("/api/train")
def api_train(req: TrainRequest):
    items, inter = _load_dataset()
    try:
        result = train_recommender(
            items, inter,
            n_components=req.n_components,
            candidate_k=req.candidate_k,
            n_popular=req.n_popular,
            relevance_threshold=req.relevance_threshold,
            test_ratio=req.test_ratio,
            eval_k=req.eval_k,
            max_users=req.max_users,
            ranker_params=req.ranker_params,
            random_state=req.random_state,
        )
    except (RuntimeError, ValueError) as e:
        raise HTTPException(400, str(e))

    result.artifacts.settings["report"] = _train_payload(result)
    save_artifacts(result.artifacts, MODEL_PATH)
    _state["artifacts"] = result.artifacts
    _state["last_train_result"] = result
    return _train_payload(result)


@app.get("/api/model/status")
def api_model_status():
    if _state["artifacts"] is None and not os.path.exists(MODEL_PATH):
        return {"trained": False, "faiss": HAS_FAISS}
    art = _require_model()
    report = art.settings.get("report", {})
    return {"trained": True, "faiss": HAS_FAISS, "info": report.get("info", {}),
            "metrics": report.get("metrics", {}), "quality": report.get("quality")}


@app.get("/api/model/report")
def api_model_report():
    art = _require_model()
    return art.settings.get("report", {})


@app.get("/api/users")
def api_users(limit: int = 200):
    _, inter = _load_dataset()
    counts = inter.groupby("user_id").size().sort_values(ascending=False)
    # mix of heavy, regular and light users so demo can show all behaviours
    idx = np.unique(np.linspace(0, len(counts) - 1, min(limit, len(counts))).astype(int))
    sel = counts.iloc[idx]
    return {"users": [{"user_id": u, "n_ratings": int(n)} for u, n in sel.items()]}


@app.get("/api/users/{user_id}/history")
def api_user_history(user_id: str, n: int = 30):
    art = _require_model()
    _, inter = _load_dataset()
    if user_id not in art.emb.user_index:
        raise HTTPException(404, f"Unknown user {user_id}")
    return rec_mod.user_history(art, inter, user_id, n)


@app.get("/api/items/search")
def api_items_search(q: str = "", limit: int = 20):
    items, inter = _load_dataset()
    pop = inter.groupby("item_id").size()
    df = items.assign(n_ratings=items["item_id"].map(pop).fillna(0).astype(int))
    if q.strip():
        df = df[df["title"].str.contains(q.strip(), case=False, regex=False, na=False)]
    df = df.sort_values("n_ratings", ascending=False).head(limit)
    return {"items": df.replace({np.nan: None}).to_dict(orient="records")}


@app.get("/api/recommend/{user_id}")
def api_recommend(user_id: str, k: int = 10, strategy: str = "hybrid"):
    if strategy not in STRATEGIES:
        raise HTTPException(400, f"strategy must be one of {STRATEGIES}")
    art = _require_model()
    try:
        recs = rec_mod.recommend_for_user(art, user_id, k, strategy)
    except KeyError:
        raise HTTPException(404, f"Unknown user {user_id}")
    return {"user_id": user_id, "strategy": strategy, "items": recs}


@app.get("/api/recommend/{user_id}/compare")
def api_recommend_compare(user_id: str, k: int = 10):
    art = _require_model()
    if user_id not in art.emb.user_index:
        raise HTTPException(404, f"Unknown user {user_id}")
    return {
        "user_id": user_id,
        "labels": STRATEGY_LABELS,
        "results": {s: rec_mod.recommend_for_user(art, user_id, k, s) for s in STRATEGIES},
    }


@app.post("/api/recommend/cold-start")
def api_cold_start(req: ColdStartRequest):
    art = _require_model()
    ratings = req.ratings or [5.0] * len(req.item_ids)
    if len(ratings) != len(req.item_ids):
        raise HTTPException(400, "ratings must match item_ids length")
    try:
        recs = rec_mod.recommend_cold_start(art, req.item_ids, ratings, req.k, req.strategy)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"strategy": req.strategy, "items": recs}


@app.get("/api/items/{item_id}/similar")
def api_similar(item_id: str, k: int = 10):
    art = _require_model()
    if item_id not in art.emb.item_index:
        raise HTTPException(404, f"Unknown item {item_id}")
    items = art.items.set_index("item_id")
    return {
        "item": {"item_id": item_id, **items.loc[item_id].replace({np.nan: None}).to_dict()},
        "similar": rec_mod.similar_items(art, item_id, k),
    }


@app.get("/api/analytics/embedding-map")
def api_embedding_map(max_points: int = 1500):
    return {"points": rec_mod.embedding_map(_require_model(), max_points)}


@app.get("/")
def root():
    return {"status": "ok", "service": "hybrid-recommendation-api", "faiss": HAS_FAISS}
