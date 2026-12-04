"""Configuration centrale du serveur (variables d'environnement)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env_list(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
GEMINI_FALLBACK_MODELS = _env_list(
    "GEMINI_FALLBACK_MODELS",
    "gemini-3.5-flash,gemini-3.5-flash-lite,gemini-3.8-flash",
)
GEMINI_MODELS = list(dict.fromkeys([GEMINI_MODEL, *GEMINI_FALLBACK_MODELS]))

CURRENCY = os.getenv("CURRENCY", "MAD").strip().upper()
CORS_ORIGINS = _env_list(
    "CORS_ORIGINS",
    "http://localhost:4200,http://127.0.0.1:4200",
)

_database_path = Path(os.getenv("DATABASE_PATH", "data/sales.db"))
DATABASE_PATH = _database_path if _database_path.is_absolute() else BASE_DIR / _database_path

AI_CACHE_SECONDS = int(os.getenv("AI_CACHE_SECONDS", "900"))
ANALYTICS_CACHE_SECONDS = int(os.getenv("ANALYTICS_CACHE_SECONDS", "300"))
