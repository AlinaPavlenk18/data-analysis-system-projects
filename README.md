# Проєкт з розробки системи аналізу даних

Проєктні роботи з курсу «Проєкт з розробки системи аналізу даних»


| № | Проєкт | Моделі та методи | Стек |
|---|---|---|---|
| 1 | [Прогнозування цін нерухомості](project1_real_estate_price_prediction/) | Random Forest, XGBoost, LightGBM, sklearn Pipeline, K-fold CV | FastAPI, React + Plotly, Docker |
| 2 | [Прогнозування попиту в рітейлі](project2_retail_demand_forecasting/app_ml_rest_api/) | Гібрид Prophet + LightGBM, лагові ознаки, рекурсивний прогноз | FastAPI, React + MUI, Jupyter, Docker |
| 3 | [Гібридна рекомендаційна система](project3_hybrid_recommender_system/) | TruncatedSVD + FAISS, LGBMRanker (lambdarank), fold-in | FastAPI, React + Plotly, Docker |

Звіти у форматі PDF лежать у папці [reports/](reports/).

## Швидкий старт

Кожен проєкт запускається окремо (вони використовують ті самі порти, тому одночасно працює лише один):

```bash
cd <папка проєкту>          # для проєкту 2: project2_retail_demand_forecasting/app_ml_rest_api
docker compose up --build   # UI: http://localhost:4173, API: http://localhost:8000/docs
```

Детальні інструкції (локальний запуск, дані Kaggle, API) — у README кожного проєкту.

## CI

Для кожного проєкту налаштовано GitHub Actions (`.github/workflows/ci-projectN.yml`):
тести pytest → збірка фронтенду → збірка Docker-образів. Workflow запускається лише тоді, коли змінюються файли відповідного проєкту.
