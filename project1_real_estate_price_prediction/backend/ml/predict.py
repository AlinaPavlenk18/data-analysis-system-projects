"""
Single-property and batch prediction helpers that reuse a trained pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd


def predict_single(pipeline, feature_cols: List[str], values: Dict[str, Any]) -> float:
    row = {col: values.get(col, None) for col in feature_cols}
    X = pd.DataFrame([row], columns=feature_cols)
    pred = pipeline.predict(X)[0]
    return float(pred)


def predict_batch(pipeline, feature_cols: List[str], df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in feature_cols if c not in df.columns]
    for c in missing:
        df[c] = None
    X = df[feature_cols].copy()
    preds = pipeline.predict(X)
    out = df.copy()
    out["predicted_price"] = preds
    if "price" in out.columns:
        out["error"] = out["predicted_price"] - out["price"]
        out["abs_pct_error"] = (out["error"].abs() / out["price"].abs().replace(0, pd.NA)) * 100
    return out
