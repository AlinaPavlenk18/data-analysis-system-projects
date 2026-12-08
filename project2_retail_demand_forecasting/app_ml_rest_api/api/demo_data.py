"""Generate a small synthetic dataset in the exact Kaggle 'Store Sales' (Favorita) file format."""
from pathlib import Path

import numpy as np
import pandas as pd

FAMILIES = ["GROCERY I", "BEVERAGES", "PRODUCE", "CLEANING", "DAIRY"]
HOLIDAYS = ["2016-01-01", "2016-05-01", "2016-08-10", "2016-11-02", "2016-12-25",
            "2017-01-01", "2017-05-01", "2017-05-26", "2017-08-10"]


def generate_demo(data_dir: Path, n_stores: int = 10, end: str = "2017-08-15", seed: int = 42) -> None:
    """Write train.csv, stores.csv, oil.csv, holidays_events.csv into data_dir."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", end)
    t = np.arange(len(dates))
    hol = dates.isin(pd.to_datetime(HOLIDAYS)).astype(float)
    oil = pd.Series(45 + np.cumsum(rng.normal(0, 0.6, len(dates))), index=dates).clip(28, 65)
    rows, rid = [], 0
    for s in range(1, n_stores + 1):
        for f_i, fam in enumerate(FAMILIES):
            base = rng.uniform(150, 900) * (1 + 0.3 * f_i)
            promo = rng.poisson(2, len(dates)).astype(float)
            for start in rng.integers(0, len(dates) - 14, 6):          # promo campaigns
                promo[start:start + 10] += rng.integers(8, 20)
            weekly = 1 + 0.22 * (dates.dayofweek >= 5) + 0.05 * (dates.dayofweek == 4)
            yearly = 1 + 0.12 * np.sin(2 * np.pi * (dates.dayofyear - 60) / 365.25)
            sales = base * weekly * yearly * (1 + 0.0004 * t) * (1 + 0.012 * promo) * (1 + 0.25 * hol)
            sales = np.round(sales * rng.normal(1, 0.06, len(dates)), 2)
            keep = ~((dates.month == 12) & (dates.day == 25))           # stores closed, like Favorita
            df = pd.DataFrame({"date": dates[keep], "store_nbr": s, "family": fam,
                               "sales": sales[keep], "onpromotion": promo[keep].astype(int)})
            rows.append(df)
    train = pd.concat(rows, ignore_index=True)
    train.insert(0, "id", np.arange(len(train)))
    train.to_csv(data_dir / "train.csv", index=False)
    cities = ["Quito", "Guayaquil", "Cuenca", "Ambato", "Manta"]
    pd.DataFrame({"store_nbr": range(1, n_stores + 1),
                  "city": [cities[i % 5] for i in range(n_stores)], "state": "Demo",
                  "type": [("A", "B", "C", "D", "E")[i % 5] for i in range(n_stores)],
                  "cluster": range(1, n_stores + 1)}).to_csv(data_dir / "stores.csv", index=False)
    pd.DataFrame({"date": dates, "dcoilwtico": oil.round(2).values}).to_csv(data_dir / "oil.csv", index=False)
    pd.DataFrame({"date": HOLIDAYS, "type": "Holiday", "locale": "National", "locale_name": "Ecuador",
                  "description": "Demo holiday", "transferred": False}).to_csv(data_dir / "holidays_events.csv", index=False)
