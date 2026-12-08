"""
FastAPI backend for the Real Estate Price Prediction POC.
Serves data/EDA/training/prediction/analytics endpoints consumed by the
React frontend. No training happens implicitly - only in POST /api/train.
"""

from __future__ import annotations

import io
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from data.generate_data import generate
from data.load_kaggle_data import download as download_kaggle_dataset
from data.dataset_utils import (
    KAGGLE_PRESETS,
    find_preset,
    load_csv_from_url,
    parse_kaggle_ref,
    prepare_housing_frame,
)
from ml import eda as eda_mod
from ml import aggregation as agg_mod
from ml import sensitivity as sens_mod
from ml.preprocessing import TARGET_COL, get_all_feature_columns
from ml.predict import predict_batch, predict_single
from ml.train import TrainResult, load_model, save_model, train_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "properties.csv")
KAGGLE_DATA_PATH = os.path.join(BASE_DIR, "data", "kaggle_housing.csv")
CUSTOM_DATA_PATH = os.path.join(BASE_DIR, "data", "custom_dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
META_PATH = os.path.join(MODEL_DIR, "meta.joblib")
os.makedirs(MODEL_DIR, exist_ok=True)

app = FastAPI(title="Real Estate Price Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_state: Dict[str, Any] = {
    "df": None,
    "pipeline": None,
    "meta": None,
    "last_train_result": None,
    "dataset_source": None,  # "synthetic" | "kaggle" | "custom"
}


def _load_dataset() -> pd.DataFrame:
    if _state["df"] is None:
        if not os.path.exists(DATA_PATH):
            raise HTTPException(404, "Dataset not found. Generate synthetic data, load the Kaggle dataset, or upload a CSV first.")
        _state["df"] = pd.read_csv(DATA_PATH)
        _state["dataset_source"] = "synthetic"
    return _state["df"]


def _set_active_dataset(df: pd.DataFrame, source: str) -> None:
    """Swap the active dataset and invalidate any previously trained model,
    since it was fit against a (possibly) different schema."""
    _state["df"] = df
    _state["dataset_source"] = source
    _state["pipeline"] = None
    _state["meta"] = None
    _state["last_train_result"] = None
    for p in (MODEL_PATH, META_PATH):
        if os.path.exists(p):
            os.remove(p)


def _require_model():
    if _state["pipeline"] is None:
        if os.path.exists(MODEL_PATH) and os.path.exists(META_PATH):
            pipeline, meta = load_model(MODEL_PATH, META_PATH)
            _state["pipeline"] = pipeline
            _state["meta"] = meta
        else:
            raise HTTPException(400, "No trained model available. Train a model first.")
    return _state["pipeline"], _state["meta"]


class GenerateDataRequest(BaseModel):
    n: int = 20000
    seed: int = 42


class LoadKaggleRequest(BaseModel):
    """Load by preset id, owner/slug, competition name, or full Kaggle URL."""
    dataset_slug: Optional[str] = None
    url: Optional[str] = None
    kind: Optional[str] = None  # "dataset" | "competition"


class LoadUrlRequest(BaseModel):
    url: str


class TrainRequest(BaseModel):
    feature_cols: List[str]
    model_type: str = "random_forest"
    model_params: Dict[str, Any] = {}
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: Optional[int] = None
    outlier_strategy: str = "none"  # none | clip | remove | both
    iqr_multiplier: float = 1.5


class SinglePredictRequest(BaseModel):
    values: Dict[str, Any]


class SensitivityNumericRequest(BaseModel):
    baseline: Dict[str, Any]
    target_feature: str
    value_min: float
    value_max: float
    steps: int = 25


class SensitivityCategoricalRequest(BaseModel):
    baseline: Dict[str, Any]
    target_feature: str
    categories: List[str]


class AggregationRequest(BaseModel):
    group_by: str
    use_full_dataset: bool = True  # score whole dataset vs just held-out test rows

@app.post("/api/data/generate")
def api_generate_data(req: GenerateDataRequest):
    df = generate(req.n, req.seed)
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    _set_active_dataset(df, "synthetic")
    return {"n_rows": len(df), "n_cols": df.shape[1], "columns": list(df.columns), "source": "synthetic"}


@app.get("/api/data/kaggle-presets")
def api_kaggle_presets():
    """Datasets listed in the course assignment (section 6.2)."""
    return {"presets": KAGGLE_PRESETS}


@app.post("/api/data/load-kaggle")
def api_load_kaggle(req: LoadKaggleRequest = LoadKaggleRequest()):
    """Download a Kaggle dataset/competition through kagglehub and activate it.

    Body: `{ "dataset_slug" | "url", "kind"? }`. Requires Kaggle API credentials.
    """
    raw = (req.url or req.dataset_slug or "").strip()
    if not raw:
        raw = KAGGLE_PRESETS[0]["slug"]

    preset = find_preset(raw)
    if preset:
        kind = preset["kind"]
        ref = preset["slug"]
        label = preset["label"]
    else:
        try:
            kind, ref = parse_kaggle_ref(raw)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if req.kind in ("dataset", "competition"):
            kind = req.kind
        label = ref

    try:
        path = download_kaggle_dataset(KAGGLE_DATA_PATH, dataset_slug=ref, kind=kind)
    except Exception as exc:
        raise HTTPException(
            502,
            f"Не вдалося завантажити «{label}» з Kaggle ({exc}). "
            f"Перевірте credentials (~/.kaggle/kaggle.json) "
            f"або завантажте CSV вручну / вставте пряме посилання на файл.",
        ) from exc

    if not os.path.exists(path):
        raise HTTPException(502, f"Kaggle downloader did not produce a CSV file at {path}")

    try:
        df = prepare_housing_frame(pd.read_csv(path))
    except Exception as exc:
        raise HTTPException(400, f"Не вдалося підготувати датасет: {exc}") from exc

    df.to_csv(KAGGLE_DATA_PATH, index=False)
    _set_active_dataset(df, "kaggle")
    return {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "columns": list(df.columns),
        "source": "kaggle",
        "ref": ref,
        "kind": kind,
        "label": label,
    }


@app.post("/api/data/load-url")
def api_load_url(req: LoadUrlRequest):
    """Load a CSV from a direct HTTP(S) URL (GitHub raw, Dropbox, etc.)."""
    try:
        df = prepare_housing_frame(load_csv_from_url(req.url))
    except Exception as exc:
        raise HTTPException(400, f"Не вдалося завантажити з URL: {exc}") from exc

    os.makedirs(os.path.dirname(CUSTOM_DATA_PATH), exist_ok=True)
    df.to_csv(CUSTOM_DATA_PATH, index=False)
    _set_active_dataset(df, "url")
    return {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "columns": list(df.columns),
        "source": "url",
        "url": req.url,
    }


@app.post("/api/data/upload")
async def api_upload_dataset(file: UploadFile = File(...)):
    """Upload a local CSV (e.g. manually downloaded from Kaggle)."""
    content = await file.read()
    try:
        df = prepare_housing_frame(pd.read_csv(io.BytesIO(content)))
    except Exception as exc:
        raise HTTPException(400, f"Не вдалося прочитати CSV: {exc}") from exc
    os.makedirs(os.path.dirname(CUSTOM_DATA_PATH), exist_ok=True)
    df.to_csv(CUSTOM_DATA_PATH, index=False)
    _set_active_dataset(df, "custom")
    return {"n_rows": len(df), "n_cols": df.shape[1], "columns": list(df.columns), "source": "custom"}


@app.get("/api/data/source")
def api_data_source():
    if _state["df"] is None:
        return {"source": None, "loaded": False}
    return {
        "source": _state["dataset_source"],
        "loaded": True,
        "n_rows": len(_state["df"]),
        "n_cols": _state["df"].shape[1],
        "columns": list(_state["df"].columns),
    }


@app.get("/api/data/columns")
def api_columns():
    df = _load_dataset()
    features = get_all_feature_columns(df)
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numeric]
    return {"all_features": features, "numeric": numeric, "categorical": categorical, "target": TARGET_COL}


@app.get("/api/data/sample")
def api_sample(n: int = 20):
    df = _load_dataset()
    sample = df.sample(min(n, len(df)), random_state=1)
    return sample.replace({np.nan: None}).to_dict(orient="records")


@app.get("/api/data/categories/{column}")
def api_categories(column: str):
    df = _load_dataset()
    if column not in df.columns:
        raise HTTPException(404, f"Unknown column {column}")
    return {"column": column, "values": sorted(df[column].dropna().unique().tolist(), key=str)}

@app.get("/api/eda/overview")
def api_eda_overview():
    return eda_mod.dataset_overview(_load_dataset())


@app.get("/api/eda/missing")
def api_eda_missing():
    return eda_mod.missing_report(_load_dataset())


@app.get("/api/eda/summary")
def api_eda_summary():
    return eda_mod.numeric_summary(_load_dataset())


@app.get("/api/eda/outliers")
def api_eda_outliers(iqr_multiplier: float = 1.5):
    return eda_mod.outlier_report(_load_dataset(), iqr_multiplier=iqr_multiplier)


@app.get("/api/eda/outliers/treatment")
def api_eda_outlier_treatment(column: str = TARGET_COL, iqr_multiplier: float = 1.5):
    df = _load_dataset()
    if column not in df.columns:
        raise HTTPException(404, f"Column '{column}' not found")
    try:
        return eda_mod.outlier_treatment_preview(df, column, iqr_multiplier)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/eda/report")
def api_eda_report():
    """Static EDA charts rendered with Matplotlib + Seaborn (base64 PNG)."""
    return eda_mod.static_report(_load_dataset(), target_col=TARGET_COL)


@app.get("/api/eda/correlation")
def api_eda_correlation():
    return eda_mod.correlation_matrix(_load_dataset())


@app.get("/api/eda/pca")
def api_eda_pca(n_components: int = 5):
    return eda_mod.run_pca(_load_dataset(), n_components=n_components)

@app.post("/api/train")
def api_train(req: TrainRequest):
    df = _load_dataset()
    if not req.feature_cols:
        raise HTTPException(400, "feature_cols must not be empty")

    try:
        result: TrainResult = train_model(
            df=df,
            feature_cols=req.feature_cols,
            target_col=TARGET_COL,
            model_type=req.model_type,
            model_params=req.model_params,
            test_size=req.test_size,
            random_state=req.random_state,
            cv_folds=req.cv_folds,
            outlier_strategy=req.outlier_strategy,
            iqr_multiplier=req.iqr_multiplier,
        )
    except (RuntimeError, ValueError) as e:
        raise HTTPException(400, str(e))

    save_model(result, MODEL_PATH, META_PATH)
    _state["pipeline"] = result.pipeline
    _state["meta"] = {
        "model_type": result.model_type,
        "feature_cols": result.feature_cols,
        "numeric_cols": result.numeric_cols,
        "categorical_cols": result.categorical_cols,
        "metrics": result.metrics,
        "cv_metrics": result.cv_metrics,
        "quality": result.quality,
        "test_size": result.test_size,
        "n_train": result.n_train,
        "n_test": result.n_test,
        "test_index": result.test_index,
        "outlier_handling": result.outlier_handling,
    }
    _state["last_train_result"] = result

    return {
        "model_type": result.model_type,
        "feature_cols": result.feature_cols,
        "metrics": result.metrics,
        "cv_metrics": result.cv_metrics,
        "quality": result.quality,
        "outlier_handling": result.outlier_handling,
        "feature_importance": result.feature_importance[:40],
        "actual_vs_predicted": result.actual_vs_predicted[:2000],
        "residuals": result.residuals[:2000],
        "error_distribution": result.error_distribution,
        "train_seconds": result.train_seconds,
        "n_train": result.n_train,
        "n_test": result.n_test,
        "test_size": result.test_size,
    }


@app.get("/api/model/status")
def api_model_status():
    if _state["meta"] is None and not os.path.exists(META_PATH):
        return {"trained": False}
    _, meta = _require_model()
    return {"trained": True, **{k: v for k, v in meta.items() if k != "test_index"}}


@app.post("/api/predict/single")
def api_predict_single(req: SinglePredictRequest):
    pipeline, meta = _require_model()
    pred = predict_single(pipeline, meta["feature_cols"], req.values)
    # Assignment POC: ±5% market band + confidence proxy from hold-out MAPE if available
    metrics = meta.get("metrics") or {}
    mape = metrics.get("mape")
    if mape is not None and mape == mape:  # not NaN
        confidence = float(max(0.5, min(0.99, 1.0 - float(mape) / 100.0)))
    else:
        confidence = 0.85
    return {
        "predicted_price": pred,
        "price_range": {"min": float(pred * 0.95), "max": float(pred * 1.05)},
        "confidence": confidence,
    }


@app.post("/api/predict/batch")
async def api_predict_batch(file: UploadFile = File(...)):
    pipeline, meta = _require_model()
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    out = predict_batch(pipeline, meta["feature_cols"], df)
    _state["last_batch_predictions"] = out
    preview = out.head(200).replace({np.nan: None})
    return {
        "n_rows": len(out),
        "columns": list(out.columns),
        "preview": preview.to_dict(orient="records"),
    }


@app.get("/api/predict/batch/export")
def api_predict_batch_export():
    out = _state.get("last_batch_predictions")
    if out is None:
        raise HTTPException(400, "No batch prediction available. Run a batch prediction first.")
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=batch_predictions.csv"},
    )

@app.get("/api/analytics/actual-vs-predicted")
def api_avp():
    if _state.get("last_train_result") is None:
        raise HTTPException(400, "Train a model first.")
    r: TrainResult = _state["last_train_result"]
    return {"actual_vs_predicted": r.actual_vs_predicted, "residuals": r.residuals}


@app.post("/api/analytics/sensitivity/numeric")
def api_sensitivity_numeric(req: SensitivityNumericRequest):
    pipeline, meta = _require_model()
    result = sens_mod.numeric_sensitivity(
        pipeline, meta["feature_cols"], req.baseline, req.target_feature,
        req.value_min, req.value_max, req.steps,
    )
    return {"target_feature": req.target_feature, "points": result}


@app.post("/api/analytics/sensitivity/categorical")
def api_sensitivity_categorical(req: SensitivityCategoricalRequest):
    pipeline, meta = _require_model()
    result = sens_mod.categorical_sensitivity(
        pipeline, meta["feature_cols"], req.baseline, req.target_feature, req.categories,
    )
    return {"target_feature": req.target_feature, "points": result}


@app.post("/api/analytics/aggregation")
def api_aggregation(req: AggregationRequest):
    pipeline, meta = _require_model()
    df = _load_dataset()

    if req.use_full_dataset:
        scored = df.copy()
    else:
        if _state.get("last_train_result") is None:
            raise HTTPException(400, "No held-out test set available; train a model in this session first.")
        test_idx = _state["last_train_result"].test_index
        scored = df.loc[test_idx].copy()

    X = scored[meta["feature_cols"]]
    scored["predicted_price"] = pipeline.predict(X)

    if req.group_by not in scored.columns:
        raise HTTPException(404, f"Unknown column {req.group_by}")

    rows = agg_mod.aggregate_by_category(scored, req.group_by)
    return {"group_by": req.group_by, "rows": rows}


@app.get("/api/analytics/aggregation/export")
def api_aggregation_export(group_by: str, use_full_dataset: bool = True):
    resp = api_aggregation(AggregationRequest(group_by=group_by, use_full_dataset=use_full_dataset))
    out_df = pd.DataFrame(resp["rows"])
    buf = io.StringIO()
    out_df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=aggregation_{group_by}.csv"},
    )


@app.get("/")
def root():
    return {"status": "ok", "service": "real-estate-price-prediction-api"}