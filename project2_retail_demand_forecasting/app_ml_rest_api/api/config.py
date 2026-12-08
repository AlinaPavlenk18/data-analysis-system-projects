"""Configuration. Paths are resolved relative to the project files, not the CWD."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data" / "favorita"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "models"))
RANDOM_STATE = 42
BASE_BACKEND = os.getenv("BASE_BACKEND", "auto")          # auto | prophet | ridge
AUTO_RETRAIN_HOURS = float(os.getenv("AUTO_RETRAIN_HOURS", "0"))  # 0 = disabled
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")]
