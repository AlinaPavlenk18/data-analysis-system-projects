import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import pytest

from data.generate_data import generate


def test_kaggle_env_file_helper_reads_credentials(tmp_path, monkeypatch):
    from data import load_kaggle_data

    env_path = tmp_path / ".env"
    env_path.write_text("KAGGLE_USERNAME=testuser\nKAGGLE_KEY=testkey\n", encoding="utf-8")

    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    loaded = load_kaggle_data._load_env_file(env_path)

    assert loaded is True
    assert os.getenv("KAGGLE_USERNAME") == "testuser"
    assert os.getenv("KAGGLE_KEY") == "testkey"


def test_kaggle_loader_download_contract_exists():
    from data.load_kaggle_data import download

    assert callable(download)

from ml import aggregation as agg_mod
from ml import eda as eda_mod
from ml import sensitivity as sens_mod
from ml.predict import predict_batch, predict_single
from ml.preprocessing import TARGET_COL, get_all_feature_columns
from ml.train import train_model


@pytest.fixture(scope="module")
def df():
    return generate(n=1500, seed=1)


def test_generate_shape(df):
    assert len(df) == 1500
    assert df.shape[1] >= 35
    assert TARGET_COL in df.columns
    assert (df[TARGET_COL] > 0).all()


def test_generate_has_missing_values(df):
    assert df.isna().sum().sum() > 0


@pytest.fixture(scope="module")
def trained(df):
    features = get_all_feature_columns(df)
    result = train_model(
        df=df,
        feature_cols=features,
        target_col=TARGET_COL,
        model_type="random_forest",
        model_params={"n_estimators": 30, "max_depth": 8},
        test_size=0.2,
        cv_folds=3,
    )
    return result


def test_training_metrics_reasonable(trained):
    assert trained.metrics["r2"] > 0.5
    assert trained.metrics["mae"] > 0
    assert trained.metrics["rmse"] >= trained.metrics["mae"]
    assert trained.n_train > trained.n_test


def test_training_cv(trained):
    assert trained.cv_metrics is not None
    assert trained.cv_metrics["folds"] == 3
    assert len(trained.cv_metrics["mae_per_fold"]) == 3


def test_feature_importance_present(trained):
    assert len(trained.feature_importance) > 0
    total = sum(f["importance"] for f in trained.feature_importance)
    assert total == pytest.approx(1.0, abs=0.05)


def test_single_prediction(df, trained):
    row = df.iloc[0].to_dict()
    pred = predict_single(trained.pipeline, trained.feature_cols, row)
    assert pred > 0


def test_batch_prediction(df, trained):
    sample = df.sample(20, random_state=2)
    out = predict_batch(trained.pipeline, trained.feature_cols, sample)
    assert "predicted_price" in out.columns
    assert len(out) == 20
    assert (out["predicted_price"] > 0).all()


def test_numeric_sensitivity(df, trained):
    baseline = df.iloc[0].to_dict()
    points = sens_mod.numeric_sensitivity(
        trained.pipeline, trained.feature_cols, baseline, "living_area_sqft", 500, 4000, steps=5
    )
    assert len(points) == 5
    assert all(p["predicted_price"] > 0 for p in points)


def test_categorical_sensitivity(df, trained):
    baseline = df.iloc[0].to_dict()
    points = sens_mod.categorical_sensitivity(
        trained.pipeline, trained.feature_cols, baseline, "condition",
        ["poor", "fair", "good", "very_good", "excellent"],
    )
    assert len(points) == 5
    # generally, better condition -> higher predicted price on average trend
    assert points[-1]["predicted_price"] > points[0]["predicted_price"] * 0.8


def test_aggregation(df, trained):
    scored = df.copy()
    scored["predicted_price"] = trained.pipeline.predict(scored[trained.feature_cols])
    rows = agg_mod.aggregate_by_category(scored, "city")
    assert len(rows) > 0
    assert "record_count" in rows[0]
    assert "mean_abs_pct_error" in rows[0]


def test_eda_missing_report(df):
    report = eda_mod.missing_report(df)
    assert isinstance(report, list)
    assert all("missing_pct" in r for r in report)


def test_eda_outliers(df):
    report = eda_mod.outlier_report(df, columns=["price", "living_area_sqft"])
    assert len(report) == 2


def test_eda_pca(df):
    result = eda_mod.run_pca(df, n_components=3)
    assert len(result["explained_variance_ratio"]) == 3
    assert result["cumulative_variance_ratio"][-1] <= 1.0001


@pytest.mark.parametrize("strategy", ["clip", "remove", "both"])
def test_outlier_handling_strategies(df, strategy):
    features = [c for c in get_all_feature_columns(df)][:15]
    result = train_model(
        df, features, TARGET_COL, "random_forest", {"n_estimators": 20},
        test_size=0.2, outlier_strategy=strategy, iqr_multiplier=1.5,
    )
    assert result.outlier_handling["strategy"] == strategy
    if strategy in ("remove", "both"):
        assert result.outlier_handling["train_rows_removed"] > 0
    # test set must stay untouched
    assert result.n_test == int(np.ceil(len(df) * 0.2))
    assert result.metrics["r2"] > 0


def test_outlier_treatment_preview(df):
    res = eda_mod.outlier_treatment_preview(df, TARGET_COL, 1.5)
    assert res["stats"]["clipped"]["max"] <= res["upper_bound"] + 1e-6
    assert res["stats"]["removed"]["count"] == res["stats"]["original"]["count"] - res["n_outliers"]


def test_static_report_renders_png(df):
    charts = eda_mod.static_report(df, TARGET_COL)
    assert len(charts) >= 3
    import base64
    assert base64.b64decode(charts[0]["image"])[:4] == b"\x89PNG"
