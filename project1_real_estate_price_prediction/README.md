# Property Value Studio — Real Estate Price Prediction POC

POC для прогнозування цін нерухомості: **FastAPI** (Python, sklearn/XGBoost/LightGBM) бекенд
+ **React (Vite)** фронтенд. Streamlit і Flask навмисно не використовуються.

## Структура проєкту

```
project1_real_estate_price_prediction/
├── backend/
│   ├── app.py                  # FastAPI: усі REST-ендпоінти
│   ├── data/
│   │   └── generate_data.py    # генерація ~20k синтетичних об'єктів, 50+ колонок
│   ├── ml/
│   │   ├── preprocessing.py    # ColumnTransformer / Pipeline
│   │   ├── train.py            # тренування RF/XGB/LGBM, hold-out + K-fold CV
│   │   ├── predict.py          # single/batch inference
│   │   ├── sensitivity.py      # числова та категоріальна чутливість
│   │   ├── aggregation.py      # агрегація по категоріях
│   │   └── eda.py              # summary, пропуски, IQR-викиди, кореляція, PCA
│   ├── models/                 # model.joblib + meta.joblib (після тренування)
│   ├── tests/test_basic.py     # pytest: генерація, тренування, прогноз, EDA
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/                   # React + Vite
│   └── src/
│       ├── api/client.js       # fetch-клієнт до FastAPI
│       ├── components/         # Plot.jsx (Plotly), MetricCard.jsx
│       └── pages/               # EDAPage, TrainingPage, PredictionPage, AnalyticsPage
├── docker-compose.yml
└── README.md
```

## Швидкий старт (без Docker)

### 1. Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python data/generate_data.py --n 20000     # генерує backend/data/properties.csv

pytest tests/ -v                           # автотести

python -m uvicorn app:app --reload --port 8000  # API на http://localhost:8000
```

Документація Swagger: `http://localhost:8000/docs`.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev                                 # http://localhost:5173
```

Vite dev-сервер проксує `/api/*` на `http://localhost:8000` (див. `vite.config.js`).
Для іншої адреси бекенда — скопіюйте `.env.example` у `.env` і змініть `VITE_API_URL`.

### 3. Docker (обидва сервіси одразу)

```bash
docker compose up --build
```

Backend: `http://localhost:8000`, frontend: `http://localhost:4173`.

## Дані

`generate_data.py` створює ~20 000 об'єктів у 20 містах США з **53 колонками**:
геолокація, фізичні характеристики (площа, кімнати, вік), тип/стан, amenities
(pool/basement/garden/fireplace/view/solar), якість сусідства (school/safety/
walkability score, crime rate), економічні змінні (income, mortgage rate,
unemployment, property tax) + навмисно нерелевантна фіча (`num_photos`) для
перевірки, що модель її не переоцінює.

**Ціна** генерується нелінійно: `city_base_$/sqft × area^0.92` як основа, з
мультиплікативними ефектами типу/стану/кухні, взаємодією bedrooms×bathrooms,
насичувальним штрафом за вік (компенсованим ремонтом), посиленим ефектом
басейну в теплих містах, логарифмічним бонусом за якість сусідства, ефектом
відстані до центру, макро-множником (дохід/ставка) + мультиплікативний
log-normal шум і ~1.5% викидів (проблемні/люксові продажі). Ніяка фіча не
є прямою похідною price (без leakage).

Датасет також містить керовану частку пропусків (MCAR, кілька колонок,
2–6%) — пайплайн обробляє їх через `SimpleImputer` (медіана/мода).

## ML-пайплайн

`sklearn.Pipeline([("preprocess", ColumnTransformer(...)), ("model", estimator)])`

- Числові: `SimpleImputer(median)` → `StandardScaler`
- Категоріальні: `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`
- Викиди (опційно, вибір у UI): `IQRClipper` — обрізання числових ознак до
  меж `[Q1−k·IQR, Q3+k·IQR]` всередині пайплайна, та/або видалення рядків з
  викидами ціни. Застосовується **лише до train-частини** (і train-фолдів CV),
  тестова вибірка не змінюється.
- Модель: `RandomForestRegressor` / `XGBRegressor` / `LGBMRegressor` (параметри
  налаштовуються в UI)
- Валідація: hold-out train/test split (налаштовується, 10–40%) **та**
  опційна `KFold` крос-валідація (2–10 блоків) — обидві доступні одночасно
- Модель зберігається через `joblib.dump` (`models/model.joblib` +
  `models/meta.joblib` з метаданими ознак/метрик)

## Розділення інтерфейсів (важливо)

Три незалежні набори контролів, які НІКОЛИ не перетинаються:

1. **Ознаки тренування** (сторінка «Тренування») — впливають лише на те, що
   потрапляє в `ColumnTransformer` при наступному натисканні **Train Model**.
2. **Параметри прогнозу** (сторінка «Прогноз») — значення конкретного об'єкта
   для inference через уже натреновану модель.
3. **Ознаки аналітики** (сторінка «Аналітика») — які колонки використовуються
   для агрегації / sensitivity-аналізу поверх уже натренованої моделі.

Зміна параметрів прогнозу чи аналітики **ніколи** не перезапускає тренування.

## API (основні ендпоінти)

| Метод | Шлях | Призначення |
|---|---|---|
| POST | `/api/data/generate` | згенерувати датасет |
| GET  | `/api/data/columns` | список ознак (числові/категоріальні) |
| GET  | `/api/eda/*` | overview / missing / outliers / correlation / pca |
| GET  | `/api/eda/outliers/treatment` | порівняння: оригінал / видалення / обрізання |
| GET  | `/api/eda/report` | статичний звіт Matplotlib + Seaborn (PNG) |
| POST | `/api/train` | тренування моделі (features, model_type, params, test_size, cv_folds) |
| GET  | `/api/model/status` | чи натренована модель + метадані |
| POST | `/api/predict/single` | прогноз для одного об'єкта |
| POST | `/api/predict/batch` | пакетний прогноз (upload CSV) |
| GET  | `/api/predict/batch/export` | експорт CSV результатів |
| GET  | `/api/analytics/actual-vs-predicted` | точки тестової вибірки |
| POST | `/api/analytics/sensitivity/numeric` | числова sensitivity |
| POST | `/api/analytics/sensitivity/categorical` | категоріальна sensitivity |
| POST | `/api/analytics/aggregation` | агрегація по категорії |
| GET  | `/api/analytics/aggregation/export` | експорт агрегації CSV |

## Верифікація (виконано під час розробки)

- ✅ `python generate_data.py` — 20 000 рядків × 53 колонки
- ✅ `pytest tests/` — 20/20 пройдено (генерація, тренування, CV, importance,
  single/batch predict, numeric/categorical sensitivity, aggregation, EDA, PCA)
- ✅ Тренування через API: RF, 60 дерев, `R²≈0.82`, `MAE≈$113k`, 3-fold CV узгоджений
- ✅ Single/batch prediction, feature importance, aggregation, sensitivity —
  усі ендпоінти перевірені через `curl`
- ✅ `uvicorn app:app` запускається і обслуговує запити

## Стек

Python 3.11+, FastAPI, pandas, NumPy, scikit-learn, XGBoost, LightGBM,
joblib, Matplotlib/Seaborn (статичний EDA-звіт),
pytest · React 18, Vite, Plotly.js.
