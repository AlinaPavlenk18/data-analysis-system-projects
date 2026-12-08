"""
Handles model training for the three supported estimators (Random Forest,
XGBoost, LightGBM), hold-out evaluation, optional K-fold cross-validation,
and feature importance extraction. Training only ever happens when this
module is called explicitly from the "Train Model" endpoint - nothing here
runs implicitly on import.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline

from ml.preprocessing import build_preprocessor, infer_column_types, iqr_target_mask

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


@dataclass
class TrainResult:
    pipeline: Pipeline
    model_type: str
    feature_cols: List[str]
    numeric_cols: List[str]
    categorical_cols: List[str]
    metrics: Dict[str, float]
    cv_metrics: Optional[Dict[str, Any]]
    quality: Dict[str, Any]
    feature_importance: List[Dict[str, Any]]
    actual_vs_predicted: List[Dict[str, float]]
    residuals: List[Dict[str, float]]
    error_distribution: Dict[str, Any]
    test_index: List[int]
    train_seconds: float
    test_size: float
    n_train: int
    n_test: int
    outlier_handling: Dict[str, Any] = field(default_factory=dict)


def _pct_within(y_true: np.ndarray, y_pred: np.ndarray, pct: float) -> float:
    denom = np.maximum(np.abs(y_true), 1e-9)
    ape = np.abs(y_true - y_pred) / denom * 100.0
    return float(np.mean(ape <= pct) * 100.0)


def assess_model_quality(metrics: Dict[str, float], cv_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    r2 = float(metrics.get("r2", 0.0))
    mape = float(metrics.get("mape", 999.0))
    within_7 = float(metrics.get("within_7pct", 0.0))
    reasons: List[str] = []
    score = 0

    if mape <= 5:
        score += 3
        reasons.append(f"MAPE {mape:.1f}% — у межах цільових 5% від ринкової вартості.")
    elif mape <= 7:
        score += 2
        reasons.append(f"MAPE {mape:.1f}% — у допустимому діапазоні POC 5–7%.")
    elif mape <= 12:
        score += 1
        reasons.append(f"MAPE {mape:.1f}% — прийнятно, але вище цільових 5–7%.")
    else:
        reasons.append(f"MAPE {mape:.1f}% — висока відносна помилка; модель слабка для інвестиційних рішень.")

    if r2 >= 0.9:
        score += 3
        reasons.append(f"R² = {r2:.3f} — модель добре пояснює варіацію цін.")
    elif r2 >= 0.75:
        score += 2
        reasons.append(f"R² = {r2:.3f} — солідне пояснення варіації.")
    elif r2 >= 0.5:
        score += 1
        reasons.append(f"R² = {r2:.3f} — середня якість підгонки.")
    else:
        reasons.append(f"R² = {r2:.3f} — слабка підгонка до даних.")

    if within_7 >= 70:
        score += 2
        reasons.append(f"{within_7:.0f}% прогнозів у межах ±7% — добрерить цілі POC.")
    elif within_7 >= 50:
        score += 1
        reasons.append(f"{within_7:.0f}% прогнозів у межах ±7% — посередньо.")
    else:
        reasons.append(f"Лише {within_7:.0f}% прогнозів у межах ±7%.")

    if cv_metrics:
        r2_gap = abs(r2 - float(cv_metrics.get("r2_mean", r2)))
        if r2_gap > 0.08:
            score -= 1
            reasons.append(
                f"Різниця hold-out R² і CV R² ({r2_gap:.3f}) — можливе перенавчання або нестабільність."
            )
        elif float(cv_metrics.get("r2_std", 0)) > 0.05:
            reasons.append("CV R² має помітний розкид між фолдами — перевірте стабільність.")
        else:
            score += 1
            reasons.append("Крос-валідація узгоджується з hold-out — модель стабільна.")

    if score >= 7:
        level, label = "excellent", "Відмінно"
        summary = "Модель натренована добре і придатна для POC-оцінки вартості."
    elif score >= 5:
        level, label = "good", "Добре"
        summary = "Якість навчання хороша; можна використовувати для прогнозів із обережністю."
    elif score >= 3:
        level, label = "fair", "Посередньо"
        summary = "Модель працює, але точність нижча за ціль POC — спробуйте інші ознаки/алгоритм."
    else:
        level, label = "poor", "Слабко"
        summary = "Якість недостатня. Перевірте дані, ознаки та гіперпараметри перед використанням."

    return {
        "level": level,
        "label": label,
        "score": score,
        "summary": summary,
        "reasons": reasons,
        
    }


def _error_distribution(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    residuals = y_true - y_pred
    denom = np.maximum(np.abs(y_true), 1e-9)
    ape = np.abs(residuals) / denom * 100.0
    bins = [0, 2.5, 5, 7, 10, 15, 25, 50, 100, float("inf")]
    labels = ["0–2.5%", "2.5–5%", "5–7%", "7–10%", "10–15%", "15–25%", "25–50%", "50–100%", ">100%"]
    counts = []
    for i in range(len(labels)):
        lo, hi = bins[i], bins[i + 1]
        counts.append(int(np.sum((ape >= lo) & (ape < hi))))
    return {
        "ape_bins": labels,
        "ape_counts": counts,
        "residual_sample": [float(r) for r in residuals[:3000]],
        "ape_sample": [float(a) for a in ape[:3000]],
    }


def _build_estimator(model_type: str, params: Dict[str, Any]):
    if model_type == "random_forest":
        return RandomForestRegressor(
            n_estimators=params.get("n_estimators", 200),
            max_depth=params.get("max_depth") or None,
            min_samples_split=params.get("min_samples_split", 2),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            max_features=params.get("max_features", "sqrt"),
            random_state=params.get("random_state", 42),
            n_jobs=-1,
        )
    elif model_type == "xgboost":
        if not HAS_XGB:
            raise RuntimeError("xgboost is not installed on the server")
        return XGBRegressor(
            n_estimators=params.get("n_estimators", 300),
            max_depth=params.get("max_depth", 6),
            learning_rate=params.get("learning_rate", 0.08),
            subsample=params.get("subsample", 0.9),
            colsample_bytree=params.get("colsample_bytree", 0.9),
            random_state=params.get("random_state", 42),
            n_jobs=-1,
        )
    elif model_type == "lightgbm":
        if not HAS_LGBM:
            raise RuntimeError("lightgbm is not installed on the server")
        return LGBMRegressor(
            n_estimators=params.get("n_estimators", 300),
            max_depth=params.get("max_depth", -1) or -1,
            learning_rate=params.get("learning_rate", 0.08),
            num_leaves=params.get("num_leaves", 31),
            subsample=params.get("subsample", 0.9),
            colsample_bytree=params.get("colsample_bytree", 0.9),
            random_state=params.get("random_state", 42),
            n_jobs=-1,
            verbosity=-1,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def _get_feature_names(preprocessor) -> List[str]:
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return []


def _extract_importance(pipeline: Pipeline, model_type: str) -> List[Dict[str, Any]]:
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocess"]
    names = _get_feature_names(preprocessor)

    if not hasattr(model, "feature_importances_"):
        return []

    importances = model.feature_importances_
    if len(names) != len(importances):
        names = [f"f_{i}" for i in range(len(importances))]

    pairs = sorted(zip(names, importances), key=lambda x: x[1], reverse=True)
    return [{"feature": n, "importance": float(v)} for n, v in pairs]


def train_model(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    model_type: str,
    model_params: Dict[str, Any],
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: Optional[int] = None,
    outlier_strategy: str = "none",
    iqr_multiplier: float = 1.5,
) -> TrainResult:
    """outlier_strategy: "none" | "clip" (winsorize numeric features) |
    "remove" (drop train rows with target outside IQR fences) | "both".
    Outlier handling touches only the training part; test/CV-validation
    folds are always evaluated on untouched data."""
    if outlier_strategy not in ("none", "clip", "remove", "both"):
        raise ValueError(f"Unknown outlier_strategy: {outlier_strategy}")
    clip = outlier_strategy in ("clip", "both")
    remove = outlier_strategy in ("remove", "both")

    def _drop_target_outliers(X_part, y_part):
        if not remove:
            return X_part, y_part
        mask = iqr_target_mask(y_part, iqr_multiplier)
        return X_part[mask], y_part[mask]

    def _make_preprocessor():
        return build_preprocessor(numeric_cols, categorical_cols, clip_outliers=clip, iqr_multiplier=iqr_multiplier)

    start = time.time()

    numeric_cols, categorical_cols = infer_column_types(df, feature_cols)
    used_cols = numeric_cols + categorical_cols

    X = df[used_cols].copy()
    y = df[target_col].copy()

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=test_size, random_state=random_state
    )

    n_train_raw = len(X_train)
    X_train, y_train = _drop_target_outliers(X_train, y_train)
    n_removed = n_train_raw - len(X_train)

    preprocessor = _make_preprocessor()
    estimator = _build_estimator(model_type, model_params or {})

    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_true = y_test.values.astype(float)
    y_hat = np.asarray(y_pred, dtype=float)

    metrics = {
        "mae": float(mean_absolute_error(y_true, y_hat)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_hat))),
        "r2": float(r2_score(y_true, y_hat)),
        "mape": float(mean_absolute_percentage_error(y_true, y_hat) * 100),
        "median_ae": float(median_absolute_error(y_true, y_hat)),
        "explained_variance": float(explained_variance_score(y_true, y_hat)),
        "max_error": float(max_error(y_true, y_hat)),
        "mean_residual": float(np.mean(y_true - y_hat)),
        "std_residual": float(np.std(y_true - y_hat)),
        "within_5pct": _pct_within(y_true, y_hat, 5.0),
        "within_7pct": _pct_within(y_true, y_hat, 7.0),
        "within_10pct": _pct_within(y_true, y_hat, 10.0),
        # Regression "loss" proxies (lower is better)
        "mse": float(mean_squared_error(y_true, y_hat)),
    }

    cv_metrics = None
    if cv_folds and cv_folds >= 2:
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        mae_folds: List[float] = []
        rmse_folds: List[float] = []
        r2_folds: List[float] = []
        mape_folds: List[float] = []
        for train_idx, test_idx in kf.split(X):
            fold_pipe = Pipeline(steps=[
                ("preprocess", _make_preprocessor()),
                ("model", _build_estimator(model_type, model_params or {})),
            ])
            X_fold_tr, y_fold_tr = _drop_target_outliers(X.iloc[train_idx], y.iloc[train_idx])
            fold_pipe.fit(X_fold_tr, y_fold_tr)
            fold_pred = fold_pipe.predict(X.iloc[test_idx])
            y_fold = y.iloc[test_idx]
            mae_folds.append(float(mean_absolute_error(y_fold, fold_pred)))
            rmse_folds.append(float(np.sqrt(mean_squared_error(y_fold, fold_pred))))
            r2_folds.append(float(r2_score(y_fold, fold_pred)))
            mape_folds.append(float(mean_absolute_percentage_error(y_fold, fold_pred) * 100))

        cv_metrics = {
            "folds": cv_folds,
            "mae_mean": float(np.mean(mae_folds)),
            "mae_std": float(np.std(mae_folds)),
            "rmse_mean": float(np.mean(rmse_folds)),
            "rmse_std": float(np.std(rmse_folds)),
            "r2_mean": float(np.mean(r2_folds)),
            "r2_std": float(np.std(r2_folds)),
            "mape_mean": float(np.mean(mape_folds)),
            "mape_std": float(np.std(mape_folds)),
            "mae_per_fold": mae_folds,
            "rmse_per_fold": rmse_folds,
            "r2_per_fold": r2_folds,
            "mape_per_fold": mape_folds,
        }

    feature_importance = _extract_importance(pipeline, model_type)
    error_distribution = _error_distribution(y_true, y_hat)
    quality = assess_model_quality(metrics, cv_metrics)

    residual = y_true - y_hat
    avp = [{"actual": float(a), "predicted": float(p)} for a, p in zip(y_true, y_hat)]
    res = [{"predicted": float(p), "residual": float(r)} for p, r in zip(y_hat, residual)]

    return TrainResult(
        pipeline=pipeline,
        model_type=model_type,
        feature_cols=used_cols,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        metrics=metrics,
        cv_metrics=cv_metrics,
        quality=quality,
        feature_importance=feature_importance,
        actual_vs_predicted=avp,
        residuals=res,
        error_distribution=error_distribution,
        test_index=list(idx_test),
        train_seconds=time.time() - start,
        test_size=test_size,
        n_train=len(X_train),
        n_test=len(X_test),
        outlier_handling={
            "strategy": outlier_strategy,
            "iqr_multiplier": iqr_multiplier,
            "train_rows_removed": int(n_removed),
        },
    )


def save_model(result: TrainResult, model_path: str, meta_path: str) -> None:
    joblib.dump(result.pipeline, model_path)
    meta = {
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
    joblib.dump(meta, meta_path)


def load_model(model_path: str, meta_path: str):
    pipeline = joblib.load(model_path)
    meta = joblib.load(meta_path)
    return pipeline, meta
