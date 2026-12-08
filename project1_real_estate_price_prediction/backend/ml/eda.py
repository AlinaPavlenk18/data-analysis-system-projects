"""
Exploratory data analysis helpers: summary statistics, missing-value report,
IQR-based outlier detection and treatment preview, correlation matrix, PCA on
numeric features, and a static Matplotlib/Seaborn report.
"""

from __future__ import annotations

import base64
import io
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless backend for the API server
import matplotlib.pyplot as plt
import seaborn as sns

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def dataset_overview(df: pd.DataFrame) -> dict:
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "numeric_cols": list(df.select_dtypes(include=[np.number]).columns),
        "categorical_cols": list(df.select_dtypes(exclude=[np.number]).columns),
    }


def missing_report(df: pd.DataFrame) -> List[dict]:
    n = len(df)
    miss = df.isna().sum()
    rows = [
        {"column": c, "missing_count": int(v), "missing_pct": float(v / n * 100)}
        for c, v in miss.items() if v > 0
    ]
    return sorted(rows, key=lambda r: r["missing_pct"], reverse=True)


def numeric_summary(df: pd.DataFrame, columns: Optional[List[str]] = None) -> List[dict]:
    cols = columns or list(df.select_dtypes(include=[np.number]).columns)
    desc = df[cols].describe().T
    desc["skew"] = df[cols].skew()
    desc = desc.reset_index().rename(columns={"index": "column"})
    return desc.to_dict(orient="records")


def outlier_report(df: pd.DataFrame, columns: Optional[List[str]] = None, iqr_multiplier: float = 1.5) -> List[dict]:
    """IQR-based outlier detection for numeric columns."""
    cols = columns or list(df.select_dtypes(include=[np.number]).columns)
    rows = []
    for c in cols:
        series = df[c].dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
        outliers = series[(series < lower) | (series > upper)]
        rows.append({
            "column": c,
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "outlier_count": int(len(outliers)),
            "outlier_pct": float(len(outliers) / len(series) * 100),
        })
    return sorted(rows, key=lambda r: r["outlier_pct"], reverse=True)


def correlation_matrix(df: pd.DataFrame, columns: Optional[List[str]] = None) -> dict:
    cols = columns or list(df.select_dtypes(include=[np.number]).columns)
    corr = df[cols].corr(numeric_only=True).round(3)
    return {
        "columns": list(corr.columns),
        "matrix": corr.values.tolist(),
    }


def run_pca(df: pd.DataFrame, columns: Optional[List[str]] = None, n_components: int = 5) -> dict:
    cols = columns or list(df.select_dtypes(include=[np.number]).columns)
    X = df[cols].copy()

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)
    X_scaled = StandardScaler().fit_transform(X_imp)

    n_components = min(n_components, X_scaled.shape[1], X_scaled.shape[0])
    pca = PCA(n_components=n_components, random_state=42)
    scores = pca.fit_transform(X_scaled)

    loadings = pd.DataFrame(
        pca.components_.T,
        index=cols,
        columns=[f"PC{i+1}" for i in range(n_components)],
    ).round(3)

    return {
        "columns_used": cols,
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "cumulative_variance_ratio": [float(v) for v in np.cumsum(pca.explained_variance_ratio_)],
        "loadings": loadings.reset_index().rename(columns={"index": "feature"}).to_dict(orient="records"),
        "scores_sample": scores[:500].tolist(),  # cap payload size for the UI scatter plot
    }


def outlier_treatment_preview(df: pd.DataFrame, column: str, iqr_multiplier: float = 1.5) -> dict:
    """Compare a numeric column before/after the two IQR treatments used in
    training: removing outlier rows vs clipping (winsorizing) to the fences."""
    series = df[column].dropna()
    if not pd.api.types.is_numeric_dtype(series):
        raise ValueError(f"Column '{column}' is not numeric")
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr

    removed = series[(series >= lower) & (series <= upper)]
    clipped = series.clip(lower, upper)

    def stats(s: pd.Series) -> dict:
        return {
            "count": int(len(s)), "mean": float(s.mean()), "median": float(s.median()),
            "std": float(s.std()), "min": float(s.min()), "max": float(s.max()),
            "skew": float(s.skew()),
        }

    rng = np.random.default_rng(0)
    def sample(s: pd.Series, n: int = 3000) -> List[float]:
        vals = s.to_numpy()
        if len(vals) > n:
            vals = rng.choice(vals, n, replace=False)
        return [float(v) for v in vals]

    return {
        "column": column,
        "lower_bound": float(lower),
        "upper_bound": float(upper),
        "n_outliers": int(len(series) - len(removed)),
        "stats": {"original": stats(series), "removed": stats(removed), "clipped": stats(clipped)},
        "samples": {"original": sample(series), "removed": sample(removed), "clipped": sample(clipped)},
    }


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def static_report(df: pd.DataFrame, target_col: str = "price", top_n: int = 8) -> List[dict]:
    """Render a small set of classic EDA charts with Matplotlib/Seaborn."""
    sns.set_theme(style="darkgrid", rc={
        "figure.facecolor": "#12152b", "axes.facecolor": "#181c38",
        "axes.edgecolor": "#3a3f63", "grid.color": "#262a4a",
        "text.color": "#e6ecff", "axes.labelcolor": "#c3cbe6",
        "xtick.color": "#8b93b8", "ytick.color": "#8b93b8",
    })
    numeric = df.select_dtypes(include=[np.number])
    charts = []

    if target_col in df.columns:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df[target_col].dropna(), bins=60, kde=True, color="#8b5cf6", ax=ax)
        ax.set_title(f"Розподіл {target_col}")
        charts.append({"title": f"Розподіл цільової змінної ({target_col})", "image": _fig_to_base64(fig)})

    outl = outlier_report(df, [c for c in numeric.columns if c != "property_id"])[:top_n]
    cols = [o["column"] for o in outl if o["outlier_count"] > 0]
    if cols:
        scaled = (numeric[cols] - numeric[cols].median()) / numeric[cols].std().replace(0, 1)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.boxplot(data=scaled, orient="h", color="#22d3ee", fliersize=2, ax=ax)
        ax.set_title("Boxplot ознак з найбільшою часткою викидів (нормовано)")
        charts.append({"title": "Викиди (boxplot, IQR)", "image": _fig_to_base64(fig)})

    miss = df.isna().mean().mul(100)
    miss = miss[miss > 0].sort_values(ascending=False)
    if not miss.empty:
        fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(miss))))
        sns.barplot(x=miss.values, y=miss.index, color="#f472b6", ax=ax)
        ax.set_xlabel("% пропусків")
        ax.set_title("Пропущені значення")
        charts.append({"title": "Пропущені значення", "image": _fig_to_base64(fig)})

    if target_col in numeric.columns:
        top = numeric.corr(numeric_only=True)[target_col].abs().sort_values(ascending=False).index[: top_n + 1]
        corr = numeric[top].corr()
        fig, ax = plt.subplots(figsize=(7.5, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                    annot_kws={"size": 7}, cbar_kws={"shrink": 0.8})
        ax.set_title(f"Кореляція: топ-{top_n} ознак з {target_col}")
        charts.append({"title": "Кореляційна матриця (Seaborn)", "image": _fig_to_base64(fig)})

    return charts
