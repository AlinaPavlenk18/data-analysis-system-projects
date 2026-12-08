# Property Value Studio — Real Estate Price Prediction

Proof-of-concept system that predicts residential property prices. It covers the whole
data science lifecycle: data loading → exploratory analysis → feature engineering →
training and comparing tree-based models → REST API → interactive web UI → Docker.

**Stack:** FastAPI · scikit-learn · XGBoost · LightGBM · React (Vite) · Plotly · Docker · pytest

## Features

- **Data sources:** synthetic generator (~20k properties, 53 columns), Kaggle presets,
  CSV by URL or file upload with automatic schema normalization.
- **EDA:** missing values, IQR outliers with a comparison of treatment strategies,
  correlations, PCA, static Matplotlib/Seaborn report.
- **Training:** Random Forest, XGBoost or LightGBM inside one scikit-learn `Pipeline`;
  hold-out split and optional K-fold cross-validation; feature importance.
- **Prediction:** single property or batch CSV with export, ±5% market band.
- **Analytics:** actual vs. predicted, numeric and categorical sensitivity analysis,
  aggregation by category.

## Results

| Dataset | Best model | R² | MAPE |
|---|---|---|---|
| Synthetic (20,000 properties) | LightGBM | 0.943 (CV 0.939 ± 0.004) | 10.8% |
| Kaggle *Housing Price Prediction* (545 properties) | XGBoost, 300 trees, depth 3 | 0.657 | 20.6% |

XGBoost is close to LightGBM on synthetic data (R² 0.940), Random Forest is clearly weaker
(0.828). Removing price "outliers" hurts quality (R² 0.94 → 0.86) because they are real
expensive properties, not errors.

## Data

### Synthetic dataset

`backend/data/generate_data.py` creates properties in 20 US cities: location, size, rooms,
age, type and condition, amenities (pool, basement, garden, fireplace, view, solar),
neighborhood quality (school, safety, walkability, crime) and economic variables
(income, mortgage rate, unemployment, property tax).

The price is generated with a known nonlinear formula: city base $/sqft × area^0.92,
type/condition multipliers, a bedrooms × bathrooms interaction, an age penalty offset by
renovation, a stronger pool effect in warm cities, neighborhood and distance effects,
log-normal noise and ~1.5% outliers. `num_photos` is a pure noise feature used to check that
the model ignores it. 2–6% of values in several columns are missing on purpose.

### Kaggle datasets

| Preset | Kaggle slug |
|---|---|
| Housing Price Prediction | `harishkumardatalab/housing-price-prediction` |
| Vietnam Housing Dataset 2024 | `nguyentiennhan/vietnam-housing-dataset-2024` |

Any other dataset can be loaded by its Kaggle URL or `owner/dataset` slug. Kaggle API
credentials are required: copy `backend/.env.example` to `backend/.env` and fill in
`KAGGLE_USERNAME` and `KAGGLE_KEY` (Kaggle → Settings → API → *Create New Token*).

## ML pipeline

```
Pipeline([
    ("preprocess", ColumnTransformer([
        numeric:     SimpleImputer(median) → [IQRClipper] → StandardScaler
        categorical: SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown="ignore")
    ])),
    ("model", RandomForestRegressor | XGBRegressor | LGBMRegressor),
])
```

- The same pipeline is used for training and prediction, so there is no train/serve skew
  and no data leakage.
- Outlier treatment (optional) is applied **only to the training part** (and training folds
  in CV); the test set stays untouched.
- The trained model is saved with `joblib` to `backend/models/`.

## Project structure

```
project1_real_estate_price_prediction/
├── backend/
│   ├── app.py               # FastAPI: all REST endpoints
│   ├── data/                # synthetic generator, Kaggle loader, schema normalization
│   ├── ml/
│   │   ├── preprocessing.py # ColumnTransformer / Pipeline, IQR clipper
│   │   ├── train.py         # RF / XGBoost / LightGBM, hold-out + K-fold CV
│   │   ├── predict.py       # single and batch inference
│   │   ├── sensitivity.py   # numeric and categorical sensitivity
│   │   ├── aggregation.py   # aggregation by category
│   │   └── eda.py           # summary, missing values, outliers, correlation, PCA
│   ├── tests/test_basic.py  # pytest suite
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/                # React + Vite + Plotly
│   └── src/
│       ├── api/client.js
│       ├── components/
│       └── pages/           # EDA, Training, Prediction, Analytics
├── docker-compose.yml
└── README.md
```

## Getting started

### Docker (recommended)

```bash
cp backend/.env.example backend/.env   # optional: only needed for Kaggle datasets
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

The Vite dev server proxies `/api/*` to `http://localhost:8000`.

## API

| Method | Path | Description |
|---|---|---|
| POST | `/api/data/generate` | Generate a synthetic dataset |
| GET | `/api/data/kaggle-presets` | List Kaggle presets |
| POST | `/api/data/load-kaggle` | Load a Kaggle dataset (preset, URL or slug) |
| POST | `/api/data/load-url` · `/api/data/upload` | Load a CSV by URL or file |
| GET | `/api/data/columns` · `/api/data/sample` | Columns and data preview |
| GET | `/api/eda/{overview,summary,missing,outliers,correlation,pca}` | Exploratory analysis |
| GET | `/api/eda/outliers/treatment` | Compare outlier treatment strategies |
| GET | `/api/eda/report` | Static Matplotlib/Seaborn report (PNG) |
| POST | `/api/train` | Train a model (features, model type, params, test size, CV folds) |
| GET | `/api/model/status` | Model status and metadata |
| POST | `/api/predict/single` · `/api/predict/batch` | Single or batch prediction |
| GET | `/api/predict/batch/export` | Export batch predictions to CSV |
| GET | `/api/analytics/actual-vs-predicted` | Test-set points |
| POST | `/api/analytics/sensitivity/{numeric,categorical}` | Sensitivity analysis |
| POST | `/api/analytics/aggregation` | Aggregation by category (+ CSV export) |

## CI

GitHub Actions (`.github/workflows/ci-project1.yml` in the repository root) runs the
pytest suite, builds the frontend and builds the Docker images on every change to this
project.

## Limitations and next steps

- The 5–7% accuracy target on synthetic data is not reached yet (MAPE ≈ 11%).
- Training on log(price), systematic hyperparameter search (Optuna), an XGBoost + LightGBM
  ensemble, SHAP explanations and model versioning (MLflow).
