"""
Central place for column typing and the sklearn Pipeline / ColumnTransformer
used for both training and inference. Keeping this separate guarantees the
exact same preprocessing is applied at train and predict time.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "price"
ID_COL = "property_id"

# Columns that must never be used as model features (identifiers / target)
NON_FEATURE_COLS = {ID_COL, TARGET_COL}


def infer_column_types(df: pd.DataFrame, candidate_features: List[str]) -> Tuple[List[str], List[str]]:
    """Split the candidate feature list into numeric vs categorical based on dtype."""
    numeric_cols, categorical_cols = [], []
    for col in candidate_features:
        if col in NON_FEATURE_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features to [Q1 - k*IQR, Q3 + k*IQR] (winsorizing).

    Bounds are learned in fit() on the training data only, so the same
    bounds are applied at predict time and no test information leaks in.
    """

    def __init__(self, iqr_multiplier: float = 1.5):
        self.iqr_multiplier = iqr_multiplier

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.iqr_multiplier * iqr
        self.upper_ = q3 + self.iqr_multiplier * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def iqr_target_mask(y: pd.Series, iqr_multiplier: float = 1.5) -> pd.Series:
    """Boolean mask of rows whose target lies inside the IQR fences."""
    q1, q3 = y.quantile(0.25), y.quantile(0.75)
    iqr = q3 - q1
    return (y >= q1 - iqr_multiplier * iqr) & (y <= q3 + iqr_multiplier * iqr)


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    clip_outliers: bool = False,
    iqr_multiplier: float = 1.5,
) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if clip_outliers:
        numeric_steps.append(("clipper", IQRClipper(iqr_multiplier=iqr_multiplier)))
    numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_all_feature_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]
