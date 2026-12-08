# Taste Graph — Hybrid Recommender System

Proof-of-concept hybrid recommender that combines collaborative filtering with content
features using a two-stage scheme: fast candidate retrieval with **SVD embeddings + FAISS**,
then precise re-ranking with **LightGBM LGBMRanker**. Works with movies and books, with a
one-click domain switch.

**Stack:** FastAPI · scikit-learn · FAISS · LightGBM · SciPy · React (Vite) · Plotly · Docker · pytest

## Features

- **Two domains:** MovieLens (movies) and Book-Crossing (books), plus synthetic data and
  custom CSV upload.
- **EDA:** sparsity, long tail of popularity, rating distribution, user activity, genres
  (authors for books), activity over time, top items.
- **Training:** SVD + FAISS candidates → LGBMRanker; honest temporal evaluation of three
  strategies (popular, SVD + FAISS, hybrid) with metrics @K, curves @K, feature importance
  and per-segment metrics.
- **Recommendations:** poster shelves for each strategy side by side, short explanations
  ("matches favourite genres", "liked by similar users", ...).
- **Cold start:** a new user rates a few items and gets recommendations instantly (fold-in,
  no retraining).
- **Similar items** and a 2D embedding map (PCA).

## Datasets

| Preset | Domain | Source | After preparation |
|---|---|---|---|
| `ml-latest-small` | Movies | GroupLens, no key needed | 610 users · 9.7k movies · 100k ratings |
| `ml-1m` | Movies | GroupLens, no key needed | 6k users · 3.9k movies · 1M ratings |
| `book-crossing` | Books | [Kaggle](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset), API key needed | 6.9k readers · 9.1k books · 115k ratings |

Book-Crossing preparation (`backend/data/load_books.py`):
- only explicit ratings 1–10 are kept (0 means "seen" — an implicit signal); the scale is
  mapped to 0.5–5 like MovieLens;
- iterative k-core filter: every reader and every book has ≥ 5 ratings;
- the **author** plays the role of the genre (~4k authors, so genre profiles are stored as
  sparse SciPy matrices);
- covers come from Open Library by ISBN (the original Amazon links return 403);
- there are no timestamps, so a seeded random order is used for the split.

For Book-Crossing, copy `backend/.env.example` to `backend/.env` and fill in
`KAGGLE_USERNAME` and `KAGGLE_KEY` (Kaggle → Settings → API → *Create New Token*).

## Model

```
                ┌────────── Stage 1: candidates ──────────┐   ┌──── Stage 2: ranking ─────┐
interactions ─► │ sparse user×item matrix ─► TruncatedSVD │   │ 10 features per           │
                │   user_emb = U·Σ,  item_emb = V         │   │ (user, candidate) pair    │
                │ FAISS IndexFlatIP ─► top-100 unseen     │──►│ LGBMRanker (lambdarank,   │──► top-N
                │ ∪ 20 popular items (cold users)         │   │ group / qid = user)       │
                └─────────────────────────────────────────┘   └───────────────────────────┘
```

**Ranker features:** SVD score, FAISS rank, candidate source, item popularity, smoothed item
average rating, item year, user activity and average rating, genre (author) affinity with the
user's history, distance from the user's typical years.

**Ranker parameters:** `num_leaves=7`, `min_child_samples=200`, `reg_lambda=5`, 150 trees.
Strong regularization was chosen experimentally: with default settings (31 leaves, 300 trees)
the ranker overfit on ~590 user groups and lost to plain SVD (NDCG@10 0.088 vs 0.101).

**Temporal evaluation (no look-ahead):**
1. Each user's history is split by time: the last 20% → **test**.
2. **Train** is split again into *base | label*. SVD + FAISS fitted on *base* produce
   candidates; the *label* period gives graded labels (2 — rated ≥ 4, 1 — rated lower,
   0 — no interaction) for the ranker.
3. SVD + FAISS are refitted on the whole train set and the three strategies are compared on
   test: Precision, Recall, NDCG, Hit rate, MAP @K, catalogue coverage and candidate recall
   (the ceiling for the ranker).
4. For serving, the embeddings are refitted on all data.

## Results (K = 10)

| Strategy | MovieLens Small NDCG@10 | Book-Crossing NDCG@10 |
|---|---|---|
| Popular (baseline) | 0.074 | 0.017 |
| SVD + FAISS | 0.104 | 0.039 |
| **Hybrid FAISS + LGBMRanker** | **0.113** | **0.052** |

- MovieLens: hit rate of the hybrid is 47.4%.
- Book-Crossing is harder (79% of readers have fewer than 20 ratings), but the ranker gives
  the biggest gain there: +32% over SVD and 2× catalogue coverage (14.5% vs 6.9%). The most
  important feature is author affinity (35% of total gain) — content features compensate for
  a weak collaborative signal.
- The hybrid is the best strategy in every user-activity segment.

## Project structure

```
project3_hybrid_recommender_system/
├── backend/
│   ├── app.py                # FastAPI: all REST endpoints
│   ├── data/
│   │   ├── generate_data.py  # synthetic users/items with latent tastes
│   │   ├── load_movielens.py # MovieLens from GroupLens
│   │   ├── load_books.py     # Book-Crossing from Kaggle via kagglehub
│   │   └── datasets.py       # preset registry and domains (movie/book, genre/author)
│   ├── ml/
│   │   ├── preprocessing.py  # schema validation, per-user temporal split
│   │   ├── embeddings.py     # TruncatedSVD + FAISS (NumPy fallback)
│   │   ├── features.py       # candidates and ranking features
│   │   ├── train.py          # LGBMRanker, metrics @K, strategy comparison
│   │   ├── recommend.py      # recommendations, cold start (fold-in), similar items, map
│   │   └── eda.py            # sparsity, long tail, activity, genres
│   ├── tests/test_basic.py   # pytest suite
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/                 # React + Vite + Plotly
│   └── src/
│       ├── api/client.js
│       ├── components/       # Plot, MetricCard, Hero, Shelf (poster shelves)
│       └── pages/            # Data, Training, Recommend, Explore
├── docker-compose.yml
└── README.md
```

## Getting started

### Docker (recommended)

```bash
cp backend/.env.example backend/.env   # optional: only needed for Book-Crossing
docker compose up --build
```

- UI: http://localhost:4173
- API docs (Swagger): http://localhost:8000/docs

### Local development

Backend (Python 3.11+):

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -v
python -m uvicorn app:app --reload --port 8000
```

Frontend (Node 20+), in a second terminal:

```bash
cd frontend
npm install
npm run dev                        # http://localhost:5173
```

The Vite dev server proxies `/api/*` to `http://localhost:8000`. Pages: `#data`,
`#training`, `#recommend`, `#explore`.

### Demo scenario

1. Switch the domain in the top bar (**Movies** / **Books**) or pick a preset on the *Data*
   page; look at the sparsity and the long tail.
2. *Training* → **Train model** (~10 s); compare the three strategies, curves @K and feature
   importance.
3. *Recommendations* → choose a user and compare the three shelves; on the *cold start* tab
   rate 3–5 favourite items.
4. *Similar & analytics* → search e.g. "Godfather" to see similar movies and the embedding map.

## API

| Method | Path | Description |
|---|---|---|
| POST | `/api/data/load-preset` | `{preset: "ml-latest-small" \| "ml-1m" \| "book-crossing"}` |
| POST | `/api/data/generate` | Synthetic data |
| POST | `/api/data/upload` | Multipart: `interactions` (+ `items`) |
| GET | `/api/eda/{overview,ratings,long-tail,activity,genres,timeline,top-items}` | Exploratory analysis |
| POST | `/api/train` | SVD / FAISS / LGBMRanker parameters → metrics |
| GET | `/api/recommend/{user_id}?k&strategy` | `popularity \| svd \| hybrid` |
| GET | `/api/recommend/{user_id}/compare` | All three strategies |
| POST | `/api/recommend/cold-start` | `{item_ids, ratings?, k, strategy}` |
| GET | `/api/items/{item_id}/similar` | Item-to-item via FAISS (cosine) |
| GET | `/api/analytics/embedding-map` | 2D PCA of item embeddings |

## CI

GitHub Actions (`.github/workflows/ci-project3.yml` in the repository root) runs the
pytest suite, builds the frontend and builds the Docker images on every change to this
project.

## Limitations and next steps

- SVD on explicit ratings; implicit-feedback models (ALS, BPR) are the next step for click
  data such as OTTO.
- `IndexFlatIP` is exact search; catalogues with millions of items need approximate indexes
  (`IVF`, `HNSW`).
- Candidate recall (39% for movies, 17% for books) limits quality — more candidate sources
  (item-to-item, genre-based, new items) would help.
- No online updates: new ratings require retraining (new users are handled by fold-in).
- The `strategy` parameter allows online A/B testing of strategies by CTR.
