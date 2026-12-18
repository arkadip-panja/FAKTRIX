"""Centralized configuration for FAKTRIX."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

SAMPLE_DATA_PATH = DATA_DIR / "sample_news.csv"
CLASSICAL_MODEL_PATH = MODELS_DIR / "faktrix_classical_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
TRANSFORMER_MODEL_DIR = MODELS_DIR / "distilbert_faktrix"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Binary label mapping matching WELFake / ISOT convention
LABEL_MAP = {0: "REAL", 1: "FAKE"}
