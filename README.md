# Data Analysis System Development Projects

Course projects for **«Проєкт з розробки системи аналізу даних»** (Data Analysis System Development Project)

Each project is a full proof-of-concept: data → exploratory analysis → model → evaluation against a
baseline → REST API → web UI → tests → Docker → CI.

| # | Project | Models and methods | Key result | Stack |
|---|---|---|---|---|
| 1 | [Real estate price prediction](project1_real_estate_price_prediction/) | Random Forest, XGBoost, LightGBM in a scikit-learn Pipeline, K-fold CV | LightGBM R² = 0.943, MAPE 10.8% | FastAPI, React + Plotly, Docker |
| 2 | [Retail demand forecasting](project2_retail_demand_forecasting/app_ml_rest_api/) | Hybrid Prophet + LightGBM on residuals, lag features, recursive forecast | WAPE 6.60% vs 7.72% (naive), whole chain | FastAPI, React + MUI, Jupyter, Docker |
| 3 | [Hybrid recommender system](project3_hybrid_recommender_system/) | TruncatedSVD + FAISS candidates, LGBMRanker (lambdarank), fold-in cold start | NDCG@10 0.113 vs 0.104 (SVD), movies | FastAPI, React + Plotly, Docker |

Project reports (PDF, in Ukrainian) are in [reports/](reports/).

## Quick start

Each project runs on its own (they use the same ports, so run one at a time):

```bash
cd <project folder>         # for project 2: project2_retail_demand_forecasting/app_ml_rest_api
docker compose up --build   # UI: http://localhost:4173 · API docs: http://localhost:8000/docs
```

Datasets and trained models are not stored in the repository. Each project's README explains how to get
the data (Kaggle credentials go to a local `.env` file created from `.env.example`) and how to run it
without Docker.

## CI

GitHub Actions workflows in [.github/workflows/](.github/workflows/), one per project:
pytest → frontend build → Docker image build. A workflow runs only when files of its project change,
and can also be started manually from the *Actions* tab.

## Repository structure

```
.
├── .github/workflows/                      # ci-project1.yml, ci-project2.yml, ci-project3.yml
├── project1_real_estate_price_prediction/  # backend/ (FastAPI + ML), frontend/ (React)
├── project2_retail_demand_forecasting/
│   └── app_ml_rest_api/                    # api/, frontend/, notebooks/, tests/
├── project3_hybrid_recommender_system/     # backend/ (FastAPI + ML), frontend/ (React)
└── reports/                                # PDF reports
```
