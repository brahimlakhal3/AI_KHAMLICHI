"""Point d'entrée FastAPI du serveur d'analyse des ventes."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import config
from .database import database_summary, init_db, seed_database
from .gemini import generate_analysis
from .ml import get_analytics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Initialisation de la base de données…")
    init_db()
    seed_database()
    logger.info("Base prête : %s", database_summary())
    logger.info("Entraînement initial des modèles…")
    await asyncio.to_thread(get_analytics, True)
    logger.info("Modèles prêts.")
    yield


app = FastAPI(
    title="Verdant — Analyse des ventes",
    description="API de ventes mensuelles, modèles ML, prévisions et analyse Gemini.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AiRequest(BaseModel):
    question: str | None = Field(default=None, max_length=500)


@app.get("/", tags=["meta"])
def root() -> dict[str, str]:
    return {
        "name": "Verdant — Analyse des ventes",
        "docs": "/docs",
        "dashboard": "/api/dashboard",
        "analysis": "/api/ai/analysis",
    }


@app.get("/api/health", tags=["meta"])
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "database": database_summary(),
        "gemini_configured": bool(config.GEMINI_API_KEY),
        "gemini_model": config.GEMINI_MODEL,
        "gemini_fallbacks": config.GEMINI_FALLBACK_MODELS,
        "currency": config.CURRENCY,
    }


@app.get("/api/dashboard", tags=["ventes"])
def dashboard() -> dict[str, object]:
    return get_analytics()


@app.post("/api/dashboard/refresh", tags=["ventes"])
def refresh_dashboard() -> dict[str, object]:
    return get_analytics(force=True)


@app.post("/api/ai/analysis", tags=["analyse"])
def ai_analysis(payload: AiRequest | None = None) -> dict[str, object]:
    analytics = get_analytics()
    question = payload.question if payload else None
    return generate_analysis(analytics, question)
