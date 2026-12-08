"""Usage (from project root): python scripts/make_demo_data.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api import config
from api.demo_data import generate_demo

generate_demo(config.DATA_DIR)
print("Demo data written to", config.DATA_DIR)
