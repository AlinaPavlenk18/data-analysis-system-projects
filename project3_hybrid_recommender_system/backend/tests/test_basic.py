import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import pytest

from data.generate_data import generate
from ml import eda as eda_mod
from ml import recommend as rec_mod
from ml.embeddings import EmbeddingModel
from ml.preprocessing import prepare_frames, temporal_split
from ml.train import ranking_metrics, train_recommender


@pytest.fixture(scope="module")
def frames():
    return prepare_frames(*generate(n_users=600, n_items=400, seed=1))


@pytest.fixture(scope="module")
def trained(frames):
    items, inter = frames
    return train_recommender(items, inter, n_components=16, candidate_k=50, max_users=600)


def test_generate_and_prepare(frames):
    items, inter = frames
    assert {"item_id", "title", "genres", "year"} <= set(items.columns)
    assert {"user_id", "item_id", "rating", "timestamp"} <= set(inter.columns)
    assert inter["rating"].between(0.5, 5.0).all()
    assert not inter.duplicated(["user_id", "item_id"]).any()


def test_prepare_rejects_missing_columns():
    with pytest.raises(ValueError):
        prepare_frames(None, pd.DataFrame({"user_id": [1], "item_id": [2]}))


def test_temporal_split_is_per_user_future(frames):
    _, inter = frames
    train, test = temporal_split(inter, 0.2)
    assert len(train) + len(test) == len(inter)
    last_train = train.groupby("user_id")["timestamp"].max()
    first_test = test.groupby("user_id")["timestamp"].min()
    common = first_test.index.intersection(last_train.index)
    assert (first_test[common] >= last_train[common]).all()


def test_embeddings_exclude_seen(frames):
    items, inter = frames
    emb = EmbeddingModel(16).fit(inter, items["item_id"])
    u = 0
    res = emb.search(emb.user_emb[[u]], [emb.seen[u]], 20)[0]
    assert len(res) == 20
    assert not np.isin(res, emb.seen[u]).any()


def test_ranking_metrics_perfect():
    m = ranking_metrics([np.array([1, 2, 3])], [{1, 2, 3}], k=3, n_items=10)
    assert m["precision"] == pytest.approx(1.0)
    assert m["ndcg"] == pytest.approx(1.0)
    assert m["hit_rate"] == 1.0


def test_training_beats_popularity(trained):
    assert set(trained.metrics) == {"popularity", "svd", "hybrid"}
    assert trained.metrics["hybrid"]["ndcg"] > trained.metrics["popularity"]["ndcg"]
    assert 0 < trained.candidate_recall <= 1
    assert sum(f["importance"] for f in trained.feature_importance) == pytest.approx(1.0, abs=1e-6)


def test_recommend_for_user(frames, trained):
    _, inter = frames
    art = trained.artifacts
    user = inter["user_id"].iloc[0]
    for strategy in ("popularity", "svd", "hybrid"):
        recs = rec_mod.recommend_for_user(art, user, 10, strategy)
        assert len(recs) == 10
        seen = set(inter.loc[inter["user_id"] == user, "item_id"])
        assert not seen & {r["item_id"] for r in recs}


def test_cold_start_and_similar(frames, trained):
    items, _ = frames
    art = trained.artifacts
    ids = list(items["item_id"].iloc[:3])
    recs = rec_mod.recommend_cold_start(art, ids, [5, 4, 5], k=5)
    assert len(recs) == 5 and not set(ids) & {r["item_id"] for r in recs}
    sim = rec_mod.similar_items(art, ids[0], 5)
    assert len(sim) == 5 and ids[0] not in {s["item_id"] for s in sim}


def test_artifacts_roundtrip(tmp_path, trained):
    from ml.train import load_artifacts, save_artifacts

    p = tmp_path / "m.joblib"
    save_artifacts(trained.artifacts, str(p))
    art = load_artifacts(str(p))
    item = art.emb.item_ids[0]
    assert rec_mod.similar_items(art, item, 3) == rec_mod.similar_items(trained.artifacts, item, 3)


def test_eda(frames):
    items, inter = frames
    ov = eda_mod.overview(items, inter)
    assert 0 < ov["sparsity"] < 1
    lt = eda_mod.long_tail(inter)
    assert lt["cum_share"][-1] == pytest.approx(100.0)
    assert len(eda_mod.genres(items, inter)) > 0


def test_api_smoke(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_mod

    monkeypatch.setattr(app_mod, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(app_mod, "ITEMS_PATH", str(tmp_path / "items.csv"))
    monkeypatch.setattr(app_mod, "INTER_PATH", str(tmp_path / "inter.csv"))
    monkeypatch.setattr(app_mod, "MODEL_PATH", str(tmp_path / "m.joblib"))
    monkeypatch.setattr(app_mod, "META_PATH", str(tmp_path / "meta.json"))
    client = TestClient(app_mod.app)

    assert client.post("/api/data/generate", json={"n_users": 400, "n_items": 300}).status_code == 200
    assert client.get("/api/eda/overview").status_code == 200
    assert client.get("/api/data/source").json()["domain"] == "movies"
    assert {p["domain"] for p in client.get("/api/data/presets").json()["presets"]} == {"movies", "books"}
    r = client.post("/api/train", json={"n_components": 16, "candidate_k": 50})
    assert r.status_code == 200, r.text
    user = client.get("/api/users?limit=5").json()["users"][0]["user_id"]
    cmp = client.get(f"/api/recommend/{user}/compare?k=5").json()
    assert set(cmp["results"]) == {"popularity", "svd", "hybrid"}
    assert client.get("/api/analytics/embedding-map?max_points=100").status_code == 200


def test_book_crossing_conversion():
    from data.load_books import convert

    books = pd.DataFrame({
        "ISBN": [f"b{i}" for i in range(6)],
        "Book-Title": [f"Book {i}" for i in range(6)],
        "Book-Author": ["A", "A", "B", "B", "C", "C"],
        "Year-Of-Publication": ["2001", "0", "1999", "2003", "2010", "abc"],
        "Image-URL-M": ["u"] * 6,
    })
    rows = [(f"u{u}", f"b{b}", (u + b) % 10 + 1) for u in range(6) for b in range(6)]
    rows += [("u0", "b0", 0), ("ghost", "b1", 0)]  # implicit ratings are dropped
    ratings = pd.DataFrame(rows, columns=["User-ID", "ISBN", "Book-Rating"])
    items, inter = convert(books, ratings, min_count=5)
    assert inter["rating"].between(0.5, 5.0).all()
    assert "ghost" not in set(inter["user_id"])
    assert set(items["genres"]) == {"A", "B", "C"}
    assert items["year"].isna().sum() == 2  # "0" and "abc" are invalid years
