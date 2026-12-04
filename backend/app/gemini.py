"""Intégration Gemini et repli local pour l'analyse textuelle."""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from . import config

logger = logging.getLogger(__name__)


class AiAnalysis(BaseModel):
    summary: str = Field(description="Synthèse en 2 à 3 phrases.")
    trends: list[str] = Field(description="Trois tendances observées maximum.")
    risks: list[str] = Field(description="Deux à trois risques maximum.")
    recommendations: list[str] = Field(
        description="Trois recommandations actionnables maximum."
    )


class AiResult(BaseModel):
    source: str
    model: str
    requested_model: str
    generated_at: str
    analysis: AiAnalysis
    note: str | None = None
    question: str | None = None


_client: genai.Client | None = None
_client_lock = threading.Lock()
_cache: AiResult | None = None
_cached_at: datetime | None = None
_cache_lock = threading.Lock()


def _get_client() -> genai.Client | None:
    global _client
    if not config.GEMINI_API_KEY:
        return None
    with _client_lock:
        if _client is None:
            _client = genai.Client(api_key=config.GEMINI_API_KEY)
        return _client


def _compact_context(analytics: dict[str, Any]) -> dict[str, Any]:
    kpis = analytics["kpis"]
    return {
        "periode": analytics["period"],
        "devise": analytics["currency"],
        "ventes_12_derniers_mois": {
            "total": kpis["total_revenue_12m"],
            "moyenne_mensuelle": kpis["avg_monthly_revenue_12m"],
            "croissance_vs_12_mois_precedents_pct": kpis["total_revenue_growth_pct"],
            "meilleur_mois": kpis["best_month"],
            "dernier_mois": kpis["last_month"],
            "variation_dernier_mois_pct": kpis["last_month_growth_pct"],
        },
        "previsions": {
            "ce_mois": kpis["current_forecast"],
            "mois_suivant": kpis["next_forecast"],
            "variation_prevue_pct": kpis["next_forecast_growth_pct"],
            "probabilite_hausse": kpis["growth_probability"],
            "probabilite_hausse_ce_mois": kpis["growth_probability_current"],
        },
        "categories_12_mois": analytics["categories"],
        "modeles_regression": analytics["regression_models"][:4],
        "modeles_classification": analytics["classification_models"][:4],
        "lecture_rapide": analytics["insights"],
        "historique_recent": analytics["recent_months"],
    }


def _build_prompt(analytics: dict[str, Any], question: str | None) -> str:
    context = json.dumps(
        _compact_context(analytics), ensure_ascii=False, indent=2
    )
    extra = (
        f"\nQuestion spécifique du dirigeant à traiter en priorité : {question}\n"
        if question
        else ""
    )
    return f"""Tu es analyste commercial senior. Tu rédiges une synthèse claire,
concrète et actionnable en français pour le dirigeant d'une PME.

Voici les données réelles de ventes, les prévisions et les performances des
modèles (en JSON) :
{context}
{extra}
Règles :
- summary : 2 à 3 phrases qui résument la situation et l'élément le plus important.
- trends : 3 tendances maximum, chiffrées et issues des données.
- risks : 2 à 3 risques maximum, concrets.
- recommendations : 3 actions prioritaires maximum, réalistes pour les 30 prochains jours.
- Utilise les montants et les pourcentages fournis. N'invente aucune donnée.
- Ne parle pas de ton fonctionnement interne ni du fait que tu es une IA.
- Si une question est posée, réponds-y dans les sections pertinentes.
- Réponds uniquement en JSON valide avec les clés summary, trends, risks,
  recommendations. Les trois listes contiennent des chaînes de caractères.
"""


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Réponse Gemini sans objet JSON.")
    return json.loads(cleaned[start : end + 1])


def _is_model_unavailable(error: Exception) -> bool:
    message = str(error).lower()
    return (
        "not_found" in message
        or "no longer available" in message
        or "is not found" in message
        or "unsupported model" in message
    )


def _local_analysis(
    analytics: dict[str, Any],
    reason: str,
    question: str | None = None,
) -> AiResult:
    kpis = analytics["kpis"]
    insights = analytics["insights"]
    categories = analytics["categories"]
    top_category = categories[0] if categories else None

    current = kpis["current_forecast"]
    next_month = kpis["next_forecast"]
    currency = analytics["currency"]
    total = kpis["total_revenue_12m"]
    growth = kpis["total_revenue_growth_pct"]
    probability = kpis["growth_probability"]

    def money(value: float) -> str:
        return f"{value:,.0f}".replace(",", " ") + f" {currency}"

    trends = [
        f"Les ventes des 12 derniers mois atteignent {money(total)}, "
        f"soit {growth:+.1f} % par rapport aux 12 mois précédents.",
        insights["seasonality"],
        (
            f"{top_category['name']} concentre {top_category['share'] * 100:.0f} % "
            "des ventes des 12 derniers mois."
            if top_category
            else "La répartition par catégorie est indisponible."
        ),
    ]

    risks = [
        f"La prévision du mois suivant ({next_month['label']}) est de "
        f"{money(next_month['value'])}, avec un intervalle de confiance de "
        f"{money(next_month['low'])} à {money(next_month['high'])}.",
        f"La probabilité de hausse du mois suivant est estimée à "
        f"{probability * 100:.0f} % ; la saisonnalité peut modifier la trajectoire.",
        (
            f"La dépendance à {top_category['name']} expose l'activité à un "
            "ralentissement de cette catégorie."
            if top_category
            else "Le nombre limité de mois d'historique réduit la fiabilité des modèles."
        ),
    ]

    recommendations = [
        f"Préparer le pic de {current['label']} : l'intervalle de prévision est "
        f"de {money(current['low'])} à {money(current['high'])}.",
        "Renforcer les actions commerciales sur la catégorie la plus contributive "
        "tout en sécurisant les catégories secondaires.",
        "Suivre chaque semaine l'écart entre ventes réelles et prévisions pour "
        "réajuster les stocks et le budget marketing.",
    ]

    if question:
        recommendations.insert(
            0,
            f"Question posée : « {question} ». Prioriser l'analyse des ventes "
            "récentes et des prévisions ci-dessus pour y répondre.",
        )

    return AiResult(
        source="local",
        model="Analyse locale",
        requested_model=config.GEMINI_MODEL,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        analysis=AiAnalysis(
            summary=(
                f"{insights['summary']} Le mois en cours est prévu à "
                f"{money(current['value'])} et le mois suivant à "
                f"{money(next_month['value'])}."
            ),
            trends=trends,
            risks=risks,
            recommendations=recommendations,
        ),
        note=reason,
        question=question,
    )


def generate_analysis(
    analytics: dict[str, Any],
    question: str | None = None,
) -> dict[str, Any]:
    global _cache, _cached_at

    question = (question or "").strip() or None
    now = datetime.now(timezone.utc)

    if question is None:
        with _cache_lock:
            if (
                _cache is not None
                and _cached_at is not None
                and (now - _cached_at).total_seconds() < config.AI_CACHE_SECONDS
            ):
                return _cache.model_dump()

    client = _get_client()
    if client is None:
        result = _local_analysis(
            analytics,
            "Clé Gemini absente : analyse locale générée à partir des mêmes données.",
            question,
        )
        if question is None:
            with _cache_lock:
                _cache = result
                _cached_at = now
        return result.model_dump()

    prompt = _build_prompt(analytics, question)
    last_error: Exception | None = None

    for model_name in config.GEMINI_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.4,
                    response_mime_type="application/json",
                    response_schema=AiAnalysis,
                ),
            )
            payload = _extract_json(response.text or "")
            analysis = AiAnalysis.model_validate(payload)
            note = None
            if model_name != config.GEMINI_MODEL:
                note = (
                    f"Le modèle demandé ({config.GEMINI_MODEL}) n'est pas disponible "
                    f"pour cette clé. Le modèle {model_name} a été utilisé."
                )
            result = AiResult(
                source="gemini",
                model=model_name,
                requested_model=config.GEMINI_MODEL,
                generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                analysis=analysis,
                note=note,
                question=question,
            )
            if question is None:
                with _cache_lock:
                    _cache = result
                    _cached_at = now
            return result.model_dump()
        except Exception as exc:
            last_error = exc
            logger.warning("Gemini (%s) indisponible : %s", model_name, exc)
            if not _is_model_unavailable(exc):
                break

    reason = "Gemini est momentanément indisponible. Analyse locale générée à partir des mêmes données."
    if last_error is not None:
        logger.warning("Dernière erreur Gemini : %s", last_error)
    result = _local_analysis(analytics, reason, question)
    if question is None:
        with _cache_lock:
            _cache = result
            _cached_at = now
    return result.model_dump()
