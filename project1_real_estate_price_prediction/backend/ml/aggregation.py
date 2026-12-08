"""
Aggregates actual vs predicted prices by a categorical column (city, state,
property_type, condition, ...): record count, mean/median actual & predicted
price, and prediction error stats.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def aggregate_by_category(df: pd.DataFrame, group_by: str) -> List[dict]:
    """`df` must contain columns: group_by, price (actual), predicted_price."""
    g = df.groupby(group_by, dropna=False)

    out = g.agg(
        record_count=("price", "count"),
        mean_actual_price=("price", "mean"),
        median_actual_price=("price", "median"),
        mean_predicted_price=("predicted_price", "mean"),
        median_predicted_price=("predicted_price", "median"),
    ).reset_index()

    err = (df["predicted_price"] - df["price"])
    abs_pct_err = (err.abs() / df["price"].replace(0, np.nan)) * 100
    tmp = df[[group_by]].copy()
    tmp["abs_error"] = err.abs()
    tmp["abs_pct_error"] = abs_pct_err
    err_agg = tmp.groupby(group_by, dropna=False).agg(
        mean_abs_error=("abs_error", "mean"),
        mean_abs_pct_error=("abs_pct_error", "mean"),
    ).reset_index()

    out = out.merge(err_agg, on=group_by, how="left")
    out = out.sort_values("record_count", ascending=False)
    out = out.rename(columns={group_by: "category"})
    out.insert(0, "group_by", group_by)
    return out.to_dict(orient="records")
