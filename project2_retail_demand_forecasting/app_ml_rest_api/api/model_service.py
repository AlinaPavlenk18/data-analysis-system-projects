"""Hybrid demand model: base seasonal model (Prophet or calendar-Ridge) + residual corrector
(LightGBM or GradientBoosting) with recursive lag features. Training, persistence, forecasting."""
from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

from . import config
from .data_store import DataStore

logger = logging.getLogger("ml_service")
FEAT_COLS = ["dow", "month", "day", "promo", "holiday", "oil", "base",
             "lag_1", "lag_7", "lag_30", "roll_7", "roll_30"]
Z90 = 1.645


class ModelNotReadyError(RuntimeError):
    """No trained model for the requested scope."""


class DataValidationError(ValueError):
    """Invalid input / not enough data."""


class CalendarRidge:
    """Fallback base model: trend + weekday + month + yearly Fourier + regressors (Ridge)."""
    name = "calendar_ridge"

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        ds = df["ds"]
        t = ((ds - self.t0).dt.days.values / 365.25)[:, None]
        doy = ds.dt.dayofyear.values[:, None] / 365.25 * 2 * np.pi
        four = np.hstack([f(k * doy) for k in (1, 2, 3) for f in (np.sin, np.cos)])
        dow = np.eye(7)[ds.dt.dayofweek.values]
        mon = np.eye(12)[ds.dt.month.values - 1]
        promo = ((df["promo"].values - self.mu) / self.sd)[:, None]
        return np.hstack([t, four, dow, mon, promo, df[["holiday"]].values, df[["oil"]].values / 50.0])

    def fit(self, df: pd.DataFrame) -> "CalendarRidge":
        self.t0 = df["ds"].min()
        self.mu, self.sd = df["promo"].mean(), (df["promo"].std() or 1.0)
        self.m = Ridge(alpha=1.0).fit(self._x(df), df["y"].values)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.m.predict(self._x(df))


class ProphetBase:
    """Prophet with promotion / holiday / oil external regressors."""
    name = "prophet"

    def fit(self, df: pd.DataFrame) -> "ProphetBase":
        from prophet import Prophet
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)
        self.regs = ["promo", "holiday"] + (["oil"] if df["oil"].std() > 0 else [])
        self.m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                         changepoint_prior_scale=0.05)
        for r in self.regs:
            self.m.add_regressor(r)
        self.m.fit(df[["ds", "y"] + self.regs])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.m.predict(df[["ds"] + self.regs])["yhat"].values


def _prophet_available() -> bool:
    try:
        import prophet  # noqa: F401
        return True
    except Exception:
        return False


def make_base():
    choice = config.BASE_BACKEND
    if choice == "prophet" or (choice == "auto" and _prophet_available()):
        return ProphetBase()
    return CalendarRidge()


def make_corrector():
    try:
        import lightgbm as lgb
        return "lightgbm", lgb.LGBMRegressor(
            n_estimators=1000, learning_rate=0.05, num_leaves=31,  # as in the assignment listing
            colsample_bytree=0.8, subsample=0.8, subsample_freq=5,  # feature_/bagging_fraction, bagging_freq
            n_jobs=1,  # small data: one thread is fastest; many threads stall inside Docker
            random_state=config.RANDOM_STATE, verbose=-1)
    except Exception:
        return "gradient_boosting", GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=config.RANDOM_STATE)


def lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Training features. Lags/rollings use shift(1) so the current day is never leaked."""
    x = pd.DataFrame({"dow": df["ds"].dt.dayofweek, "month": df["ds"].dt.month, "day": df["ds"].dt.day,
                      "promo": df["promo"], "holiday": df["holiday"], "oil": df["oil"], "base": df["base"]})
    y = df["y"]
    for k in (1, 7, 30):
        x[f"lag_{k}"] = y.shift(k)
    x["roll_7"] = y.shift(1).rolling(7).mean()
    x["roll_30"] = y.shift(1).rolling(30).mean()
    return x[FEAT_COLS]


def recursive_forecast(corrector, history_y: np.ndarray, fut: pd.DataFrame) -> np.ndarray:
    """Multi-step forecast: base + corrected residual, feeding predictions back as lags."""
    ys = list(history_y[-30:])
    out = []
    for r in fut.itertuples():
        row = [r.ds.dayofweek, r.ds.month, r.ds.day, r.promo, r.holiday, r.oil, r.base,
               ys[-1], ys[-7], ys[-30], np.mean(ys[-7:]), np.mean(ys[-30:])]
        pred = max(float(r.base + corrector.predict(pd.DataFrame([row], columns=FEAT_COLS))[0]), 0.0)
        out.append(pred)
        ys.append(pred)
    return np.array(out)


def fit_pair(df: pd.DataFrame):
    """Fit base model, then corrector on its in-sample residuals."""
    base = make_base().fit(df)
    d = df.copy()
    d["base"] = base.predict(d)
    X = lag_features(d)
    mask = X.notna().all(axis=1)
    cname, corr = make_corrector()
    corr.fit(X[mask], (d["y"] - d["base"])[mask])
    return base, corr, cname


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    e = y - p
    nz = y > 0
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "mape": float(np.abs(e[nz] / y[nz]).mean() * 100) if nz.any() else float("nan"),
            "wape": float(np.abs(e).sum() / max(y.sum(), 1e-9) * 100)}


def scope_key(store_nbr: int | None, family: str | None) -> str:
    fam = re.sub(r"[^A-Za-z0-9]+", "_", family).strip("_") if family else "all"
    return f"store{'all' if store_nbr is None else store_nbr}__{fam}"


class ModelService:
    """Trains, persists and serves per-scope hybrid models. All state is on the instance."""

    def __init__(self, data: DataStore, model_dir: Path = config.MODEL_DIR) -> None:
        self.data = data
        self.model_dir = Path(model_dir)
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.model_dir / f"{key}.joblib", self.model_dir / f"{key}.json"

    def models(self) -> list[dict[str, Any]]:
        """Metadata of all trained scopes."""
        if not self.model_dir.exists():
            return []
        return sorted((json.loads(p.read_text()) for p in self.model_dir.glob("*.json")),
                      key=lambda m: m["trained_at"], reverse=True)

    def history(self, limit: int = 20) -> list[dict]:
        f = self.model_dir / "history.jsonl"
        if not f.exists():
            return []
        return [json.loads(line) for line in f.read_text().splitlines()[-limit:]][::-1]

    def info(self) -> dict[str, Any]:
        cname, _ = make_corrector()
        return {"base_backend": make_base().name, "corrector_backend": cname,
                "random_state": config.RANDOM_STATE, "models": self.models(), "history": self.history()}

    def train(self, store_nbr: int | None = None, family: str | None = None,
              test_days: int = 28, trigger: str = "manual") -> dict[str, Any]:
        """Hold-out evaluation (naive vs base vs hybrid), then refit on all data and persist."""
        with self._lock:
            df = self.data.daily(store_nbr, family)
            if len(df) < test_days + 90:
                raise DataValidationError(f"Need at least {test_days + 90} days of data, got {len(df)}")
            logger.info("Training started: store=%s family=%s test_days=%d", store_nbr, family, test_days)
            cut = len(df) - test_days
            tr, te = df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)
            base, corr, _ = fit_pair(tr)
            te = te.assign(base=base.predict(te))
            hybrid = recursive_forecast(corr, tr["y"].values, te)
            naive = np.tile(tr["y"].values[-7:], test_days // 7 + 1)[:test_days]
            y = te["y"].values
            sigma = float(np.std(y - hybrid))

            base_f, corr_f, cname = fit_pair(df)
            imp = dict(zip(FEAT_COLS, np.asarray(corr_f.feature_importances_, dtype=float).round(4).tolist()))
            imp = {k: float(v) for k, v in imp.items()}
            hist = df.tail(120).reset_index(drop=True)
            trained_at = datetime.now(timezone.utc).isoformat()
            key = scope_key(store_nbr, family)
            artifact = {"base": base_f, "corrector": corr_f, "history": hist, "sigma": sigma,
                        "promo_level": float(df["promo"].tail(28).mean()), "oil_last": float(df["oil"].iloc[-1]),
                        "holidays": self.data.holiday_dates, "trained_at": trained_at}
            meta = {"key": key, "store_nbr": store_nbr, "family": family, "trained_at": trained_at,
                    "base_backend": base_f.name, "corrector_backend": cname, "rows": int(len(df)),
                    "date_max": str(df["ds"].max().date()), "test_days": test_days,
                    "metrics": {"naive": metrics(y, naive), "base": metrics(y, te["base"].values),
                                "hybrid": metrics(y, hybrid)},
                    "feature_importances": imp,
                    "holdout": [{"ds": d.strftime("%Y-%m-%d"), "actual": float(a), "base": float(b), "hybrid": float(h)}
                                for d, a, b, h in zip(te["ds"], y, te["base"], hybrid)]}
            self.model_dir.mkdir(parents=True, exist_ok=True)
            mp, jp = self._paths(key)
            tmp = mp.with_suffix(".tmp")
            joblib.dump(artifact, tmp)
            tmp.replace(mp)
            jp.write_text(json.dumps(meta))
            with open(self.model_dir / "history.jsonl", "a") as f:
                f.write(json.dumps({"key": key, "trained_at": trained_at, "trigger": trigger,
                                    "base_backend": base_f.name, "wape": meta["metrics"]["hybrid"]["wape"],
                                    "mae": meta["metrics"]["hybrid"]["mae"]}) + "\n")
            self._cache[key] = artifact
            logger.info("Training finished: %s hybrid WAPE=%.2f%%", key, meta["metrics"]["hybrid"]["wape"])
            return meta

    def _artifact(self, key: str) -> dict:
        if key not in self._cache:
            mp, _ = self._paths(key)
            if not mp.exists():
                raise ModelNotReadyError(f"No trained model for scope '{key}'. Train it first (POST /train).")
            self._cache[key] = joblib.load(mp)
        return self._cache[key]

    def forecast(self, store_nbr: int | None, family: str | None, horizon: int = 28,
                 promo_multiplier: float = 1.0) -> dict[str, Any]:
        """Forecast the next `horizon` days with a what-if multiplier for promotion intensity."""
        key = scope_key(store_nbr, family)
        a = self._artifact(key)
        hist = a["history"]
        dates = pd.date_range(hist["ds"].max() + pd.Timedelta(days=1), periods=horizon)
        fut = pd.DataFrame({"ds": dates, "promo": a["promo_level"] * promo_multiplier,
                            "holiday": dates.strftime("%Y-%m-%d").isin(set(a["holidays"])).astype(int),
                            "oil": a["oil_last"]})
        fut["base"] = a["base"].predict(fut)
        hyb = recursive_forecast(a["corrector"], hist["y"].values, fut)
        half = Z90 * a["sigma"]
        return {
            "store_nbr": store_nbr, "family": family, "trained_at": a["trained_at"],
            "history": [{"ds": d.strftime("%Y-%m-%d"), "y": float(v)} for d, v in zip(hist["ds"].tail(90), hist["y"].tail(90))],
            "forecast": [{"ds": d.strftime("%Y-%m-%d"), "hybrid": float(h), "base": float(max(b, 0)),
                          "lower": float(max(h - half, 0)), "upper": float(h + half)}
                         for d, h, b in zip(dates, hyb, fut["base"])],
            "total": float(hyb.sum()),
            "assumptions": {"promo_level": float(a["promo_level"] * promo_multiplier), "oil": a["oil_last"],
                            "interval": "±1.645σ of hold-out hybrid error (~90%)"},
        }

    def retrain_all(self, trigger: str = "auto") -> list[dict]:
        """Refresh every previously trained scope with the latest data."""
        out = []
        for m in self.models():
            try:
                r = self.train(m["store_nbr"], m["family"], m["test_days"], trigger)
                out.append({"key": r["key"], "ok": True})
            except Exception as e:
                logger.exception("Retrain failed for %s", m["key"])
                out.append({"key": m["key"], "ok": False, "error": str(e)})
        return out
