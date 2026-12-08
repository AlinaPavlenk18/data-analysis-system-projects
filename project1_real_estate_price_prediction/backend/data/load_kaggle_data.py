"""
data.load_kaggle_data

Small Kaggle download adapter for the real-estate POC.
Supports both public datasets and competition archives via kagglehub.

Credential hook:
    1. Put credentials in `~/.kaggle/kaggle.json` on the host
       or in the container, for example:
       {
         "username": "<your_kaggle_username>",
         "key": "<your_kaggle_key>"
       }

    2. Or expose the following environment variables in the process:
       KAGGLE_USERNAME=<your_username>
       KAGGLE_KEY=<your_key>

    3. Or place them in a `.env` file next to the backend, such as:
       backend/.env

The loader reads the environment variables first and falls back to the
local Kaggle config file if the variables are not set.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Optional, Union

try:
    import kagglehub
except Exception:
    kagglehub = None


DATASET_SLUG = "harishkumardatalab/housing-price-prediction"

KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME", "")
KAGGLE_KEY = os.getenv("KAGGLE_KEY", "")


def _load_env_file(env_path: Optional[Union[str, Path]] = None) -> bool:
    """Load `KAGGLE_USERNAME` and `KAGGLE_KEY` from a `.env` file if present.

    The helper prefers an explicit path, then a common backend-local file,
    then the repository root file, and finally the process working directory.
    """
    candidates = []
    if env_path:
        candidates.append(Path(env_path))

    backend_dir = Path(__file__).resolve().parents[1]
    candidates.extend([
        backend_dir / ".env",
        backend_dir.parent / ".env",
        Path.cwd() / ".env",
        Path("/app/.env"),
    ])

    seen = set()
    for p in candidates:
        try:
            resolved = p.resolve(strict=False)
        except Exception:
            resolved = p
        if str(resolved) in seen:
            continue
        seen.add(str(resolved))
        if not resolved.exists():
            continue

        try:
            lines = resolved.read_text(encoding="utf-8").splitlines()
            for raw in lines:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):]
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"\'')
                if key in {"KAGGLE_USERNAME", "KAGGLE_KEY"}:
                    os.environ[key] = value
        except Exception:
            continue

        return True

    return False


def _ensure_kaggle_credentials() -> None:
    """Ensure the download process can see Kaggle credentials.

    Priority order:
      1. explicit environment KAGGLE_USERNAME / KAGGLE_KEY
      2. .env file in backend or repo root
      3. ~/.kaggle/kaggle.json

    This is the exact insertion point where the user can supply the values.
    """
    global KAGGLE_USERNAME, KAGGLE_KEY

    _load_env_file()

    KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME", "")
    KAGGLE_KEY = os.getenv("KAGGLE_KEY", "")

    kaggle_dir = Path.home() / ".kaggle"
    kaggle_file = kaggle_dir / "kaggle.json"

    if not KAGGLE_USERNAME or not KAGGLE_KEY:
        if kaggle_file.exists():
            try:
                data = json.loads(kaggle_file.read_text(encoding="utf-8"))
                KAGGLE_USERNAME = str(data.get("username") or KAGGLE_USERNAME)
                KAGGLE_KEY = str(data.get("key") or KAGGLE_KEY)
                os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
                os.environ["KAGGLE_KEY"] = KAGGLE_KEY
            except Exception:
                pass

    # Normalize values into process environment for third-party kagglehub.
    if KAGGLE_USERNAME:
        os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
    if KAGGLE_KEY:
        os.environ["KAGGLE_KEY"] = KAGGLE_KEY

    if not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
        if not kaggle_file.exists():
            raise RuntimeError(
                "Missing Kaggle credentials. Place them in ~/.kaggle/kaggle.json "
                "or export KAGGLE_USERNAME / KAGGLE_KEY before calling the Kaggle loader, "
                "or keep backend/.env with the same values."
            )


def _pick_csv(repo_dir: str) -> str:
    csv_candidates = []
    for root, _, files in os.walk(repo_dir):
        for f in files:
            if f.lower().endswith(".csv"):
                csv_candidates.append(os.path.join(root, f))

    if not csv_candidates:
        raise RuntimeError(f"No CSV file found in Kaggle directory: {repo_dir}")

    # Prefer train.csv (Ames competition) over test.csv / sample_submission
    for path in csv_candidates:
        if os.path.basename(path).lower() == "train.csv":
            return path

    # Avoid submissions / test-only files when a larger alternative exists
    ranked = sorted(csv_candidates, key=lambda x: os.path.getsize(x), reverse=True)
    for path in ranked:
        name = os.path.basename(path).lower()
        if name in {"sample_submission.csv", "test.csv"}:
            continue
        return path
    return ranked[0]


def download(
    output_path: Optional[str] = None,
    dataset_slug: str = DATASET_SLUG,
    kind: str = "dataset",
) -> str:
    """
    Download a Kaggle housing dataset or competition and return the CSV path.

    Parameters
    ----------
    output_path:
        Optional absolute/relative file path where the downloaded dataset
        should be written. If omitted, return the path inside the cache.
    dataset_slug:
        Kaggle dataset slug (owner/name) or competition name.
    kind:
        "dataset" or "competition".
    """
    if kagglehub is None:
        raise RuntimeError(
            "kagglehub is required for Kaggle downloads. Install dependencies "
            "and configure Kaggle credentials."
        )

    _ensure_kaggle_credentials()

    try:
        if kind == "competition":
            download_fn = getattr(kagglehub, "competition_download", None)
            if download_fn is None:
                raise RuntimeError(
                    "Ця версія kagglehub не підтримує competition_download. "
                    "Оновіть kagglehub або завантажте train.csv вручну."
                )
            repo_dir = download_fn(dataset_slug)
        else:
            repo_dir = kagglehub.dataset_download(dataset_slug)
    except Exception as exc:
        raise RuntimeError(
            f"Unable to download Kaggle {kind} '{dataset_slug}': {exc}"
        ) from exc

    chosen = _pick_csv(repo_dir)

    if output_path:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(chosen, out_file)
        return str(out_file)

    return chosen
