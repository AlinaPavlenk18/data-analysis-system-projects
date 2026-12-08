"""Loads Kaggle 'Store Sales - Time Series Forecasting' (Favorita) files and builds daily series."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger("data_store")
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


class DataNotFoundError(FileNotFoundError):
    """Dataset files are missing."""


class ScopeNotFoundError(LookupError):
    """No rows for the requested store/family."""


class DataStore:
    """Lazy loader and aggregator. Cache lives on the instance (no module globals)."""

    def __init__(self, data_dir: Path) -> None:
        self.dir = Path(data_dir)
        self._train: pd.DataFrame | None = None
        self._train_path: Path | None = None
        self._holidays: list[str] = []
        self._oil: pd.Series | None = None
        self._cache: dict[tuple, pd.DataFrame] = {}

    def _find_train_file(self) -> Path | None:
        """Find the Kaggle training CSV even when it was renamed or extracted in a subfolder."""
        if self._train_path is not None and self._train_path.is_file():
            return self._train_path
        expected = self.dir / "train.csv"
        candidates = [expected]
        if self.dir.exists():
            candidates.extend(sorted(
                (p for p in self.dir.rglob("*") if p.suffix.lower() == ".csv" and p != expected),
                key=lambda p: (p.name.lower(), str(p).lower()),
            ))

        required = {"date", "store_nbr", "family", "sales", "onpromotion"}
        for path in candidates:
            if not path.is_file():
                continue
            try:
                if required.issubset(pd.read_csv(path, nrows=0).columns):
                    self._train_path = path
                    return path
            except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError):
                logger.debug("Skipping unreadable CSV while locating training data: %s", path)
        return None

    @property
    def available(self) -> bool:
        return self._find_train_file() is not None

    def _load(self) -> pd.DataFrame:
        if self._train is not None:
            return self._train
        path = self._find_train_file()
        if path is None:
            raise DataNotFoundError(
                f"No Kaggle Store Sales training CSV found in {self.dir}. Expected a CSV containing "
                "date, store_nbr, family, sales and onpromotion columns (the Kaggle file may have any name). "
                "Download the competition data from "
                "https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data, "
                "or run: python scripts/make_demo_data.py")
        logger.info("Loading %s", path)
        self._train_path = path
        self._train = pd.read_csv(
            path, usecols=["date", "store_nbr", "family", "sales", "onpromotion"], parse_dates=["date"],
            dtype={"store_nbr": "int16", "family": "category", "sales": "float32", "onpromotion": "int32"})
        hp = path.parent / "holidays_events.csv"
        if not hp.exists():
            hp = self.dir / "holidays_events.csv"
        if hp.exists():
            h = pd.read_csv(hp, parse_dates=["date"])
            h = h[(h["locale"] == "National") & (h["type"] != "Work Day")]
            h = h[~h["transferred"].astype(str).str.lower().eq("true")]  # drop original dates of transferred holidays
            self._holidays = sorted(h["date"].dt.strftime("%Y-%m-%d").unique())
        op = path.parent / "oil.csv"
        if not op.exists():
            op = self.dir / "oil.csv"
        if op.exists():
            o = pd.read_csv(op, parse_dates=["date"]).set_index("date")["dcoilwtico"]
            self._oil = o
        return self._train

    @property
    def holiday_dates(self) -> list[str]:
        self._load()
        return self._holidays

    def daily(self, store_nbr: int | None, family: str | None) -> pd.DataFrame:
        """Daily frame [ds, y, promo, holiday, oil] for a store/family scope (None = all)."""
        key = (store_nbr, family)
        if key in self._cache:
            return self._cache[key].copy()
        df = self._load()
        if store_nbr is not None:
            df = df[df["store_nbr"] == store_nbr]
        if family is not None:
            df = df[df["family"] == family]
        if df.empty:
            raise ScopeNotFoundError(f"No data for store_nbr={store_nbr}, family={family}")
        g = df.groupby("date", observed=True).agg(y=("sales", "sum"), promo=("onpromotion", "sum"))
        g = g.reindex(pd.date_range(g.index.min(), g.index.max())).fillna(0.0)
        g.index.name = "ds"
        g = g.reset_index()
        g["holiday"] = g["ds"].dt.strftime("%Y-%m-%d").isin(set(self._holidays)).astype(int)
        if self._oil is not None:
            g["oil"] = self._oil.reindex(g["ds"]).ffill().bfill().fillna(0.0).values
        else:
            g["oil"] = 0.0
        g[["y", "promo", "oil"]] = g[["y", "promo", "oil"]].astype(float)
        self._cache[key] = g
        return g.copy()

    def summary(self) -> dict[str, Any]:
        t = self._load()
        sp = (self._train_path.parent if self._train_path else self.dir) / "stores.csv"
        if not sp.exists():
            sp = self.dir / "stores.csv"
        if sp.exists():
            stores = pd.read_csv(sp)[["store_nbr", "city", "type"]].to_dict("records")
        else:
            stores = [{"store_nbr": int(s), "city": "", "type": ""} for s in sorted(t["store_nbr"].unique())]
        by_fam = t.groupby("family", observed=True)["sales"].sum().sort_values(ascending=False)
        by_store = t.groupby("store_nbr")["sales"].sum().sort_values(ascending=False)
        return {
            "rows": int(len(t)), "date_min": str(t["date"].min().date()), "date_max": str(t["date"].max().date()),
            "stores": stores, "families": sorted(map(str, t["family"].unique())),
            "sales_by_family": [{"name": str(k), "value": float(v)} for k, v in by_fam.items()],
            "sales_by_store": [{"name": f"#{k}", "value": float(v)} for k, v in by_store.head(15).items()],
            "has_holidays": bool(self._holidays), "has_oil": self._oil is not None,
        }

    def series(self, store_nbr: int | None, family: str | None, freq: str = "D") -> list[dict]:
        d = self.daily(store_nbr, family).set_index("ds")
        if freq in ("W", "M"):
            d = d.resample("W" if freq == "W" else "MS").agg({"y": "sum", "promo": "sum"})
        return [{"ds": i.strftime("%Y-%m-%d"), "sales": float(r.y), "promo": float(r.promo)} for i, r in d.iterrows()]

    def seasonality(self, store_nbr: int | None, family: str | None) -> dict[str, Any]:
        d = self.daily(store_nbr, family)
        d = d[d["y"] > 0]
        wd = d.groupby(d["ds"].dt.dayofweek)["y"].mean()
        mo = d.groupby(d["ds"].dt.month)["y"].mean()
        trend = d.set_index("ds")["y"].resample("MS").mean()
        hi = d["promo"] >= d["promo"].median()
        return {
            "weekday": [{"name": DAYS[i], "value": float(v)} for i, v in wd.items()],
            "month": [{"name": MONTHS[i - 1], "value": float(v)} for i, v in mo.items()],
            "trend": [{"ds": i.strftime("%Y-%m-%d"), "value": float(v)} for i, v in trend.items()],
            "promo_effect": [{"name": "Low promo", "value": float(d.loc[~hi, "y"].mean())},
                             {"name": "High promo", "value": float(d.loc[hi, "y"].mean())}],
            "holiday_effect": [{"name": "Regular day", "value": float(d.loc[d["holiday"] == 0, "y"].mean())},
                               {"name": "Holiday", "value": float(d.loc[d["holiday"] == 1, "y"].mean())
                                if (d["holiday"] == 1).any() else 0.0}],
        }
