# Retail Demand Forecasting (Kaggle Favorita) — FastAPI + React

Proof-of-concept demand forecasting system for a retail chain with automatic forecast updates and seasonal factors.

**Stack:** Prophet · LightGBM · FastAPI · React (Vite) + Material UI + Recharts · Jupyter · Docker · pytest

Hybrid forecasting: **Prophet** (trend + weekly/yearly seasonality + `promo`, `holiday`, `oil` regressors) as the base model,
corrected by **LightGBM** on lag features (`lag_1/7/30`, `roll_7/30`, all computed with `shift(1)` so the current day never leaks) with recursive multi-step forecasting.
If Prophet / LightGBM are not installed, the service falls back to a calendar-Ridge base model and sklearn GradientBoosting
(shown on the "Система" tab and in `GET /model/info`).

## Architecture
```
React (frontend/)  ──REST──▶  FastAPI (api/)  ──▶  DataStore (Kaggle CSV → daily series)
Jupyter notebook   ──REST──▶       │          └─▶  ModelService (hybrid model) ─▶ models/*.joblib
```
Neither the frontend nor the notebook imports or loads the model.

## Directory structure
```
app_ml_rest_api/
├── api/        main.py, schemas.py, model_service.py, data_store.py, demo_data.py, config.py
├── frontend/   React + Vite + recharts; tabs: Дані, Сезонність, Навчання, Прогноз, Система
├── notebooks/  demand_forecast_api_client.ipynb
├── scripts/    make_demo_data.py
├── data/favorita/   train.csv, stores.csv, oil.csv, holidays_events.csv
├── models/     trained artifacts (<scope>.joblib, <scope>.json, history.jsonl)
├── tests/      test_api.py, test_data_store.py, test_model_service.py
└── requirements.txt, requirements-extra.txt, pytest.ini, .env.example
```

## Dataset
Download from https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data and put into `data/favorita/`:
the training CSV (required; its filename can differ from `train.csv` as long as it has the Kaggle columns `date`, `store_nbr`, `family`, `sales`, and `onpromotion`), plus `stores.csv`, `oil.csv`, `holidays_events.csv` (optional but recommended).
The API searches this folder and its subfolders for the training CSV. Kaggle CLI: `kaggle competitions download -c store-sales-time-series-forecasting` and unzip into `data/favorita/`.
No Kaggle access yet? `python scripts/make_demo_data.py` writes a small synthetic dataset in the **same format**.
Each model is trained per scope = (store | all) × (product family | all); the daily series sums `sales` and `onpromotion`.
Holidays = national, non-transferred, excluding "Work Day". `weather_temp` from the assignment is not in Favorita; oil price is used as the external regressor instead.

## Installation (from `app_ml_rest_api/`)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-extra.txt   # optional: prophet + lightgbm
cd frontend; npm install; cd ..
```

## Environment configuration
Variables (all optional): `DATA_DIR`, `MODEL_DIR`, `BASE_BACKEND` (auto|prophet|ridge), `AUTO_RETRAIN_HOURS` (0 = off),
`CORS_ORIGINS`, `API_URL` (notebook), `VITE_API_URL` (frontend/.env). PowerShell: `$env:AUTO_RETRAIN_HOURS="6"`.

## Run
```bash
python -m uvicorn api.main:app --reload --port 8000     # API, docs at http://localhost:8000/docs
cd frontend && npm run dev                              # UI at http://localhost:5173
jupyter notebook notebooks/demand_forecast_api_client.ipynb
pytest
```

## Run with Docker

```bash
docker compose up --build
```
- UI: http://localhost:4173, API docs: http://localhost:8000/docs
- The Kaggle CSV files are mounted from `data/favorita/` and models are kept in `models/`
  (put the dataset there first, or run `python scripts/make_demo_data.py`).

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, dataset available, number of trained models |
| GET | `/data/summary` | rows, date range, stores, families, sales by family/store |
| GET | `/data/series?store_nbr&family&freq=D\|W\|M` | aggregated sales + promo |
| GET | `/data/seasonality?store_nbr&family` | weekday, month, trend, promo and holiday effects |
| POST | `/train` | `{store_nbr, family, test_days}` → hold-out metrics (naive / base / hybrid), importances |
| POST | `/forecast` | `{store_nbr, family, horizon≤90, promo_multiplier}` → forecast + ~90% interval |
| POST | `/retrain` | refresh all trained scopes with the latest data |
| GET | `/model/info` | backends, trained scopes, retraining history, auto-retrain setting |

Errors: `409` no trained model for scope · `404` dataset/scope not found · `422` invalid input.

```bash
curl localhost:8000/health
curl -X POST localhost:8000/train -H 'Content-Type: application/json' -d '{"store_nbr":1,"family":"BEVERAGES","test_days":28}'
curl -X POST localhost:8000/forecast -H 'Content-Type: application/json' -d '{"store_nbr":1,"family":"BEVERAGES","horizon":28,"promo_multiplier":1.5}'
```

## Automatic updates
`AUTO_RETRAIN_HOURS=N` starts a background loop in the API that retrains every saved scope every N hours on the current CSV
(drop in newer data → forecasts refresh). Manual: `POST /retrain` or the button on the "Система" tab.

## Results (hold-out 28 days, WAPE)
| Scope | Seasonal naive | Prophet | **Hybrid** |
|---|---|---|---|
| All stores × all families | 7.72% | 8.13% | **6.60%** |
| Store 44 × GROCERY I | 11.63% | — | **8.26%** |
| Store 5 × BEVERAGES | 16.78% | 12.28% | 12.54% |
| Store 19 × GROCERY I | 11.96% | 9.34% | 9.35% |
| All stores × PRODUCE | **5.86%** | — | 7.28% |

The hybrid is the most accurate in 3 of 6 scopes and is never worse than Prophet. For PRODUCE the seasonal
naive forecast wins because of structural breaks in the history — this is why every training run reports
the baseline next to the model.

## CI
GitHub Actions (`.github/workflows/ci-project2.yml` in the repository root) runs the pytest suite, builds the
frontend and builds the Docker images on every change to this project.

## Notes / limitations
* Future promotion is unknown: the forecast assumes the average of the last 28 days × `promo_multiplier` (what-if slider).
* Interval = ±1.645σ of hold-out hybrid error (not Prophet's own interval).
* LightGBM runs single-threaded (`n_jobs=1`): the series are small, and many OpenMP threads stall inside Docker.
* Training runs synchronously inside the request (seconds per scope; "all × all" on full Favorita takes longer because the 3M-row CSV is loaded once on first use).
