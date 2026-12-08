"""
Helpers for normalizing downloaded / uploaded housing CSVs so the rest of
the pipeline can always look for TARGET_COL == "price".
"""

from __future__ import annotations

import io
import re
from typing import Optional
from urllib.parse import urlparse

import pandas as pd
import requests

from ml.preprocessing import ID_COL, TARGET_COL

# Common price column aliases across the assignment datasets
PRICE_ALIASES = (
    "price",
    "saleprice",
    "sale_price",
    "house_price",
    "housing_price",
    "giá",
    "gia",
    "giá bán",
    "gia_ban",
    "giaban",
    "target",
)

# Known Kaggle sources from the course assignment (6.2)
KAGGLE_PRESETS = [
    {
        "id": "housing-price-prediction",
        "label": "Housing Price Prediction",
        "slug": "harishkumardatalab/housing-price-prediction",
        "kind": "dataset",
        "url": "https://www.kaggle.com/datasets/harishkumardatalab/housing-price-prediction",
        "description": "Базовий датасет цін житла (завдання 6.2).",
    },
    {
        "id": "vietnam-housing-2024",
        "label": "Vietnam Housing Dataset 2024",
        "slug": "nguyentiennhan/vietnam-housing-dataset-2024",
        "kind": "dataset",
        "url": "https://www.kaggle.com/datasets/nguyentiennhan/vietnam-housing-dataset-2024",
        "description": "Ринок житла В'єтнаму 2024.",
    },
]


def _norm_name(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(name).strip().lower())


def normalize_target_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a column named `price` exists, renaming common aliases if needed."""
    out = df.copy()
    if TARGET_COL in out.columns:
        return out

    by_norm = {_norm_name(c): c for c in out.columns}
    for alias in PRICE_ALIASES:
        key = _norm_name(alias)
        if key in by_norm and by_norm[key] != TARGET_COL:
            out = out.rename(columns={by_norm[key]: TARGET_COL})
            return out

    # Case-insensitive exact "price" / contains "price" as whole token
    for c in out.columns:
        n = _norm_name(c)
        if n == "price" or n.endswith("price") or n.startswith("price"):
            out = out.rename(columns={c: TARGET_COL})
            return out

    raise ValueError(
        f"Не знайдено колонку ціни (очікується '{TARGET_COL}' або аліас на кшталт "
        f"SalePrice / Price). Колонки: {list(df.columns)}"
    )


def normalize_id_column(df: pd.DataFrame) -> pd.DataFrame:
    """Map common Id columns so they are excluded from features."""
    out = df.copy()
    if ID_COL in out.columns:
        return out
    for c in out.columns:
        if _norm_name(c) in {"id", "ids", "propertyid", "houseid"}:
            out = out.rename(columns={c: ID_COL})
            break
    return out


def prepare_housing_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = normalize_id_column(df)
    out = normalize_target_column(out)
    out = out.dropna(axis=1, how="all")
    return out


def parse_kaggle_ref(raw: str) -> tuple[str, str]:
    """
    Accept a Kaggle URL or owner/slug and return (kind, ref).
    kind is 'dataset' or 'competition'.
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("Порожнє посилання або slug датасету.")

    if "kaggle.com" in text:
        path = urlparse(text).path.strip("/")
        parts = path.split("/")
        if len(parts) >= 3 and parts[0] == "datasets":
            return "dataset", f"{parts[1]}/{parts[2]}"
        if len(parts) >= 2 and parts[0] == "competitions":
            return "competition", parts[1]
        raise ValueError(
            "Не вдалося розпізнати Kaggle URL. "
            "Очікується /datasets/owner/slug або /competitions/name."
        )

    if "/" not in text:
        return "competition", text

    return "dataset", text


def load_csv_from_url(url: str, timeout: int = 60) -> pd.DataFrame:
    """Download a CSV (or zip-wrapped single CSV) from a direct HTTP(S) URL."""
    url = (url or "").strip()
    if not url:
        raise ValueError("URL порожній.")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Підтримуються лише http/https посилання.")

    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "realestate-poc/1.0"})
    resp.raise_for_status()
    content_type = (resp.headers.get("Content-Type") or "").lower()
    data = resp.content

    try:
        return pd.read_csv(io.BytesIO(data))
    except Exception:
        pass

    if "zip" in content_type or url.lower().endswith(".zip") or data[:2] == b"PK":
        import zipfile

        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError("У ZIP-архіві немає CSV-файлів.")
            # Prefer train.csv for Ames-style competitions
            preferred = next((n for n in csv_names if n.lower().endswith("train.csv")), None)
            name = preferred or sorted(csv_names, key=lambda n: zf.getinfo(n).file_size, reverse=True)[0]
            with zf.open(name) as f:
                return pd.read_csv(f)

    raise ValueError(
        "Не вдалося прочитати CSV з URL. Переконайтесь, що це пряме посилання на .csv "
        "(або ZIP з CSV), а не HTML-сторінка Kaggle."
    )


def find_preset(slug_or_id: Optional[str]) -> Optional[dict]:
    if not slug_or_id:
        return None
    key = slug_or_id.strip().lower()
    for p in KAGGLE_PRESETS:
        if p["id"] == key or p["slug"].lower() == key or p["url"].lower() == key:
            return p
    return None
