"""
Numerical and categorical sensitivity analysis: vary one feature across a
range (numeric) or across its categories (categorical) while holding every
other property characteristic fixed at a supplied baseline, and observe how
the model's prediction responds.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def numeric_sensitivity(
    pipeline,
    feature_cols: List[str],
    baseline: Dict[str, Any],
    target_feature: str,
    value_min: float,
    value_max: float,
    steps: int = 25,
) -> List[Dict[str, float]]:
    values = np.linspace(value_min, value_max, steps)
    rows = []
    for v in values:
        row = dict(baseline)
        row[target_feature] = v
        rows.append(row)
    X = pd.DataFrame(rows, columns=feature_cols)
    preds = pipeline.predict(X)
    return [{"value": float(v), "predicted_price": float(p)} for v, p in zip(values, preds)]


def categorical_sensitivity(
    pipeline,
    feature_cols: List[str],
    baseline: Dict[str, Any],
    target_feature: str,
    categories: List[str],
) -> List[Dict[str, Any]]:
    rows = []
    for c in categories:
        row = dict(baseline)
        row[target_feature] = c
        rows.append(row)
    X = pd.DataFrame(rows, columns=feature_cols)
    preds = pipeline.predict(X)
    return [{"category": c, "predicted_price": float(p)} for c, p in zip(categories, preds)]
