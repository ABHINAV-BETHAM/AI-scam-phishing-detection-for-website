from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


SAFE_MODE = env_bool("SAFE_MODE", True)
MODEL_NAME = os.getenv("MODEL_NAME", "distilbert-base-uncased-finetuned-sst-2-english")
URL_MODEL_PATH = ROOT / os.getenv("URL_MODEL_PATH", "models/url_model.joblib")
TEXT_MODEL_PATH = ROOT / os.getenv("TEXT_MODEL_PATH", "models/text_model.joblib")
HISTORY_PATH = ROOT / os.getenv("HISTORY_PATH", "data/scan_history.csv")
LOW_RISK_MAX = int(os.getenv("LOW_RISK_MAX", "34"))
MEDIUM_RISK_MAX = int(os.getenv("MEDIUM_RISK_MAX", "69"))
ALLOWED_FETCH_DOMAINS = {"example.com", "www.example.com"}
