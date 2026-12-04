"""Entraînement des modèles, évaluation et prévisions."""

from __future__ import annotations

import logging
import math
import threading
from datetime import date, datetime, timezone
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    BaggingClassifier,
    BaggingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.compose import TransformedTargetRegressor

from . import config
from .database import (
    CATEGORIES,
    add_months,
    load_category_sales,
    load_monthly_sales,
    month_label,
)

logger = logging.getLogger(__name__)

REGRESSION_FEATURES = [
    "t",
    "month_sin",
    "month_cos",
    "month_sin2",
    "month_cos2",
    "lag12",
]
CLASSIFICATION_FEATURES = [
    "t",
    "month_sin",
    "month_cos",
    "month_sin2",
    "month_cos2",
    "lag1",
    "lag2",
    "lag3",
    "roll3",
    "lag12",
]
HORIZON = 2
TEST_MONTHS = 6
FRENCH_MONTHS = [
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
]

ModelSpec = tuple[str, str, Callable[[], Any]]


# ---------------------------------------------------------------------------
# Préparation des données
# ---------------------------------------------------------------------------


def _prepare_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["month_date"] = pd.to_datetime(frame["month"] + "-01")
    frame = frame.sort_values("month_date").reset_index(drop=True)
    frame["t"] = np.arange(len(frame), dtype=float)
    frame["month_num"] = frame["month_date"].dt.month.astype(int)
    frame["month_sin"] = np.sin(2 * np.pi * (frame["month_num"] - 1) / 12)
    frame["month_cos"] = np.cos(2 * np.pi * (frame["month_num"] - 1) / 12)
    frame["month_sin2"] = np.sin(4 * np.pi * (frame["month_num"] - 1) / 12)
    frame["month_cos2"] = np.cos(4 * np.pi * (frame["month_num"] - 1) / 12)
    frame["lag1"] = frame["revenue"].shift(1)
    frame["lag2"] = frame["revenue"].shift(2)
    frame["lag3"] = frame["revenue"].shift(3)
    frame["roll3"] = frame["revenue"].shift(1).rolling(3).mean()
    frame["lag12"] = frame["revenue"].shift(12)
    frame["growth"] = (frame["revenue"] > frame["revenue"].shift(1)).astype(int)
    return frame


def _feature_row(
    t: int,
    month_date: date,
    history: list[float],
    columns: list[str],
) -> pd.DataFrame:
    month_number = month_date.month
    values = {
        "t": float(t),
        "month_sin": math.sin(2 * math.pi * (month_number - 1) / 12),
        "month_cos": math.cos(2 * math.pi * (month_number - 1) / 12),
        "month_sin2": math.sin(4 * math.pi * (month_number - 1) / 12),
        "month_cos2": math.cos(4 * math.pi * (month_number - 1) / 12),
        "lag1": float(history[-1]),
        "lag2": float(history[-2]),
        "lag3": float(history[-3]),
        "roll3": float(np.mean(history[-3:])),
        "lag12": float(history[-12]),
    }
    return pd.DataFrame([values], columns=columns)


# ---------------------------------------------------------------------------
# Fabriques de modèles
# ---------------------------------------------------------------------------


def _forest_regressor() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )


def _svr_regressor() -> TransformedTargetRegressor:
    return TransformedTargetRegressor(
        regressor=Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svr", SVR(kernel="rbf", C=500, epsilon=0.02, gamma="scale")),
            ]
        ),
        transformer=StandardScaler(),
    )


def _regression_specs() -> list[ModelSpec]:
    return [
        ("Régression linéaire", "Base", lambda: LinearRegression()),
        (
            "Arbre de décision",
            "Base",
            lambda: DecisionTreeRegressor(
                max_depth=4, min_samples_leaf=2, random_state=42
            ),
        ),
        ("Forêt aléatoire", "Base", _forest_regressor),
        ("SVM (RBF)", "Base", _svr_regressor),
        (
            "Voting (LR + RF + SVM)",
            "Ensemble",
            lambda: VotingRegressor(
                estimators=[
                    ("linear", LinearRegression()),
                    ("forest", _forest_regressor()),
                    ("svm", _svr_regressor()),
                ]
            ),
        ),
        (
            "Bagging (arbres)",
            "Ensemble",
            lambda: BaggingRegressor(
                estimator=DecisionTreeRegressor(
                    max_depth=4, min_samples_leaf=2, random_state=42
                ),
                n_estimators=50,
                random_state=42,
            ),
        ),
        (
            "Stacking (LR + RF + SVM)",
            "Ensemble",
            lambda: StackingRegressor(
                estimators=[
                    ("linear", LinearRegression()),
                    ("forest", _forest_regressor()),
                    ("svm", _svr_regressor()),
                ],
                final_estimator=Ridge(alpha=1.0),
                cv=3,
            ),
        ),
    ]


def _forest_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def _logistic_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _svc_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                SVC(
                    kernel="rbf",
                    C=10,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _classification_specs() -> list[ModelSpec]:
    return [
        ("Régression logistique", "Base", _logistic_pipeline),
        (
            "Naive Bayes",
            "Base",
            lambda: Pipeline(
                [("scaler", StandardScaler()), ("clf", GaussianNB())]
            ),
        ),
        (
            "Arbre de décision",
            "Base",
            lambda: DecisionTreeClassifier(
                max_depth=4,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        ("Forêt aléatoire", "Base", _forest_classifier),
        ("SVM (RBF)", "Base", _svc_pipeline),
        (
            "Voting (LR + RF + SVM)",
            "Ensemble",
            lambda: VotingClassifier(
                estimators=[
                    ("logistic", _logistic_pipeline()),
                    ("forest", _forest_classifier()),
                    ("svm", _svc_pipeline()),
                ],
                voting="soft",
            ),
        ),
        (
            "Bagging (arbres)",
            "Ensemble",
            lambda: BaggingClassifier(
                estimator=DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                ),
                n_estimators=50,
                random_state=42,
            ),
        ),
        (
            "Stacking (LR + RF + SVM)",
            "Ensemble",
            lambda: StackingClassifier(
                estimators=[
                    ("logistic", _logistic_pipeline()),
                    ("forest", _forest_classifier()),
                    ("svm", _svc_pipeline()),
                ],
                final_estimator=LogisticRegression(
                    max_iter=2000, class_weight="balanced", random_state=42
                ),
                cv=3,
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Évaluation et prévision
# ---------------------------------------------------------------------------


def _safe_float(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _recursive_forecast(
    model: Any,
    history_frame: pd.DataFrame,
    horizon: int = HORIZON,
) -> list[float]:
    history = [float(value) for value in history_frame["revenue"].tolist()]
    last_month = history_frame["month_date"].iloc[-1].date()
    start_index = len(history_frame)

    predictions: list[float] = []
    for step in range(1, horizon + 1):
        target_month = add_months(last_month, step)
        row = _feature_row(
            start_index + step - 1,
            target_month,
            history,
            REGRESSION_FEATURES,
        )
        prediction = float(model.predict(row)[0])
        prediction = max(0.0, prediction)
        predictions.append(prediction)
        history.append(prediction)

    return predictions


def _predict_probability(model: Any, row: pd.DataFrame) -> float | None:
    try:
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(row)
            if probabilities.ndim == 2 and probabilities.shape[1] > 1:
                return float(probabilities[0][1])
            return float(probabilities[0][0])
        prediction = model.predict(row)
        return float(prediction[0])
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Probabilité indisponible pour %s: %s", type(model).__name__, exc)
        return None


def _evaluate_regression(
    specs: list[ModelSpec],
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    full_frame: pd.DataFrame,
    history_frame: pd.DataFrame,
) -> list[dict[str, Any]]:
    x_train = train_frame[REGRESSION_FEATURES]
    y_train = train_frame["revenue"]
    x_test = test_frame[REGRESSION_FEATURES]
    y_test = test_frame["revenue"]

    results: list[dict[str, Any]] = []
    for name, family, factory in specs:
        try:
            model = factory()
            model.fit(x_train, y_train)
            predictions = model.predict(x_test)

            metrics = {
                "name": name,
                "family": family,
                "r2": _safe_float(r2_score(y_test, predictions), 4),
                "mae": _safe_float(mean_absolute_error(y_test, predictions), 2),
                "rmse": _safe_float(
                    math.sqrt(mean_squared_error(y_test, predictions)), 2
                ),
            }

            final_model = factory()
            final_model.fit(full_frame[REGRESSION_FEATURES], full_frame["revenue"])
            forecasts = _recursive_forecast(final_model, history_frame)

            metrics["forecast"] = [_safe_float(value, 2) for value in forecasts]
            results.append(metrics)
        except Exception as exc:
            logger.warning("Modèle de régression ignoré (%s): %s", name, exc)

    results.sort(
        key=lambda item: (
            item["r2"] if item["r2"] is not None else -999.0,
            -(item["mae"] if item["mae"] is not None else 999_999_999.0),
        ),
        reverse=True,
    )
    return results


def _evaluate_classification(
    specs: list[ModelSpec],
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    full_frame: pd.DataFrame,
    history_frame: pd.DataFrame,
    forecast_revenues: list[float],
) -> list[dict[str, Any]]:
    x_train = train_frame[CLASSIFICATION_FEATURES]
    y_train = train_frame["growth"]
    x_test = test_frame[CLASSIFICATION_FEATURES]
    y_test = test_frame["growth"]

    history = [float(value) for value in history_frame["revenue"].tolist()]
    last_month = history_frame["month_date"].iloc[-1].date()
    current_row = _feature_row(
        len(history_frame),
        add_months(last_month, 1),
        history,
        CLASSIFICATION_FEATURES,
    )
    next_history = history + [float(forecast_revenues[0])]
    next_row = _feature_row(
        len(history_frame) + 1,
        add_months(last_month, 2),
        next_history,
        CLASSIFICATION_FEATURES,
    )

    results: list[dict[str, Any]] = []
    for name, family, factory in specs:
        try:
            model = factory()
            model.fit(x_train, y_train)
            predictions = model.predict(x_test)

            metrics = {
                "name": name,
                "family": family,
                "accuracy": _safe_float(accuracy_score(y_test, predictions), 4),
                "precision": _safe_float(
                    precision_score(y_test, predictions, zero_division=0), 4
                ),
                "recall": _safe_float(
                    recall_score(y_test, predictions, zero_division=0), 4
                ),
                "f1": _safe_float(f1_score(y_test, predictions, zero_division=0), 4),
            }

            final_model = factory()
            final_model.fit(
                full_frame[CLASSIFICATION_FEATURES], full_frame["growth"]
            )
            metrics["current_probability"] = _safe_float(
                _predict_probability(final_model, current_row), 4
            )
            metrics["next_probability"] = _safe_float(
                _predict_probability(final_model, next_row), 4
            )
            results.append(metrics)
        except Exception as exc:
            logger.warning("Modèle de classification ignoré (%s): %s", name, exc)

    results.sort(
        key=lambda item: (
            item["f1"] if item["f1"] is not None else -1.0,
            item["accuracy"] if item["accuracy"] is not None else -1.0,
        ),
        reverse=True,
    )
    return results


# ---------------------------------------------------------------------------
# Agrégats et réponse API
# ---------------------------------------------------------------------------


def _growth(current: float, previous: float) -> float:
    if previous == 0:
        return 0.0
    return round((current / previous - 1) * 100, 2)


def _money(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ") + f" {config.CURRENCY}"


def _category_breakdown(
    category_rows: list[dict[str, Any]], monthly_frame: pd.DataFrame
) -> list[dict[str, Any]]:
    categories = pd.DataFrame(category_rows)
    categories["month_date"] = pd.to_datetime(categories["month"] + "-01")
    categories = categories.sort_values("month_date")

    last_months = set(monthly_frame["month"].tail(12))
    previous_months = set(monthly_frame["month"].iloc[-24:-12])

    last = categories[categories["month"].isin(last_months)]
    previous = categories[categories["month"].isin(previous_months)]
    last_totals = last.groupby("category")["revenue"].sum()
    previous_totals = previous.groupby("category")["revenue"].sum()
    grand_total = float(last_totals.sum()) or 1.0

    result = []
    for category, revenue in last_totals.sort_values(ascending=False).items():
        previous_revenue = float(previous_totals.get(category, 0.0))
        result.append(
            {
                "name": str(category),
                "revenue": _safe_float(revenue, 2),
                "share": _safe_float(float(revenue) / grand_total, 4),
                "growth_pct": _growth(float(revenue), previous_revenue),
            }
        )
    return result


def _insights(
    frame: pd.DataFrame,
    category_breakdown: list[dict[str, Any]],
    best_model_name: str,
    current_forecast: float,
    next_forecast: float,
    current_label: str,
    next_label: str,
) -> dict[str, str]:
    last_three = float(frame["revenue"].tail(3).mean())
    previous_three = float(frame["revenue"].iloc[-6:-3].mean())
    recent_growth = _growth(last_three, previous_three)

    seasonal = frame.groupby("month_num")["revenue"].mean()
    best_month_number = int(seasonal.idxmax())
    worst_month_number = int(seasonal.idxmin())

    top_category = category_breakdown[0] if category_breakdown else None
    top_category_text = (
        f"{top_category['name']} représente {top_category['share'] * 100:.0f} % "
        "des ventes des 12 derniers mois."
        if top_category
        else "La répartition par catégorie est indisponible."
    )

    trend_direction = "progressent" if recent_growth >= 0 else "reculent"
    summary = (
        f"Les ventes des trois derniers mois {trend_direction} de "
        f"{abs(recent_growth):.1f} % par rapport aux trois mois précédents. "
        f"Le modèle retenu est {best_model_name}."
    )

    return {
        "summary": summary,
        "trend": (
            f"Moyenne des 3 derniers mois : {_money(last_three)} "
            f"({recent_growth:+.1f} % vs les 3 mois précédents)."
        ),
        "seasonality": (
            f"{FRENCH_MONTHS[best_month_number - 1].capitalize()} est le mois "
            f"le plus fort en moyenne ; {FRENCH_MONTHS[worst_month_number - 1]} "
            "est le plus faible."
        ),
        "top_category": top_category_text,
        "forecast_note": (
            f"Prévision {current_label} : {_money(current_forecast)} ; "
            f"{next_label} : {_money(next_forecast)}."
        ),
    }


def _build_response(
    frame: pd.DataFrame,
    category_rows: list[dict[str, Any]],
    regression_results: list[dict[str, Any]],
    classification_results: list[dict[str, Any]],
    train_size: int,
    test_size: int,
) -> dict[str, Any]:
    if not regression_results:
        raise RuntimeError("Aucun modèle de régression n'a pu être entraîné.")

    best = regression_results[0]
    forecasts = best.get("forecast") or []
    if len(forecasts) < HORIZON or any(value is None for value in forecasts):
        last_revenue = float(frame["revenue"].iloc[-1])
        forecasts = [last_revenue * 1.01, last_revenue * 1.01**2]

    current_forecast = float(forecasts[0])
    next_forecast = float(forecasts[1])
    rmse = float(best.get("rmse") or current_forecast * 0.08)

    current_low = max(0.0, current_forecast - 1.28 * rmse)
    current_high = current_forecast + 1.28 * rmse
    next_low = max(0.0, next_forecast - 1.28 * rmse * math.sqrt(2))
    next_high = next_forecast + 1.28 * rmse * math.sqrt(2)

    last_month_date = frame["month_date"].iloc[-1].date()
    current_month_date = add_months(last_month_date, 1)
    next_month_date = add_months(last_month_date, 2)
    current_month = current_month_date.strftime("%Y-%m")
    next_month = next_month_date.strftime("%Y-%m")
    current_label = month_label(current_month)
    next_label = month_label(next_month)

    probabilities = [
        item["next_probability"]
        for item in classification_results
        if item.get("next_probability") is not None
    ]
    current_probabilities = [
        item["current_probability"]
        for item in classification_results
        if item.get("current_probability") is not None
    ]
    growth_probability = (
        round(float(np.mean(probabilities)), 4) if probabilities else 0.5
    )
    current_growth_probability = (
        round(float(np.mean(current_probabilities)), 4)
        if current_probabilities
        else 0.5
    )

    last_twelve = frame.tail(12)
    previous_twelve = frame.iloc[-24:-12]
    last_month = frame.iloc[-1]
    previous_month = frame.iloc[-2]
    best_month = last_twelve.loc[last_twelve["revenue"].idxmax()]

    category_breakdown = _category_breakdown(category_rows, frame)

    actual_series = []
    for row in frame.tail(24).itertuples():
        actual_series.append(
            {
                "month": row.month,
                "label": month_label(row.month),
                "revenue": _safe_float(row.revenue, 2),
                "orders": int(row.orders),
                "is_forecast": False,
                "low": None,
                "high": None,
            }
        )

    forecast_series = [
        {
            "month": current_month,
            "label": current_label,
            "revenue": _safe_float(current_forecast, 2),
            "orders": None,
            "is_forecast": True,
            "low": _safe_float(current_low, 2),
            "high": _safe_float(current_high, 2),
        },
        {
            "month": next_month,
            "label": next_label,
            "revenue": _safe_float(next_forecast, 2),
            "orders": None,
            "is_forecast": True,
            "low": _safe_float(next_low, 2),
            "high": _safe_float(next_high, 2),
        },
    ]

    recent_months = []
    for position in range(max(0, len(frame) - 6), len(frame)):
        row = frame.iloc[position]
        previous_revenue = (
            float(frame.iloc[position - 1]["revenue"]) if position > 0 else 0.0
        )
        recent_months.append(
            {
                "month": row["month"],
                "label": month_label(row["month"]),
                "revenue": _safe_float(row["revenue"], 2),
                "orders": int(row["orders"]),
                "growth_pct": _growth(float(row["revenue"]), previous_revenue),
            }
        )

    regression_models = []
    for item in regression_results:
        regression_models.append(
            {
                "name": item["name"],
                "family": item["family"],
                "r2": item["r2"],
                "mae": item["mae"],
                "rmse": item["rmse"],
                "is_best": item is best,
            }
        )

    best_classification = classification_results[0] if classification_results else None
    classification_models = []
    for item in classification_results:
        classification_models.append(
            {
                "name": item["name"],
                "family": item["family"],
                "accuracy": item["accuracy"],
                "precision": item["precision"],
                "recall": item["recall"],
                "f1": item["f1"],
                "is_best": item is best_classification,
            }
        )

    insights = _insights(
        frame,
        category_breakdown,
        str(best["name"]),
        current_forecast,
        next_forecast,
        current_label,
        next_label,
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "currency": config.CURRENCY,
        "period": {
            "last_actual": {
                "month": str(last_month["month"]),
                "label": month_label(str(last_month["month"])),
            },
            "current": {"month": current_month, "label": current_label},
            "next": {"month": next_month, "label": next_label},
        },
        "dataset": {
            "months": int(len(frame)),
            "train": int(train_size),
            "test": int(test_size),
            "categories": len(CATEGORIES),
        },
        "kpis": {
            "total_revenue_12m": _safe_float(last_twelve["revenue"].sum(), 2),
            "total_revenue_previous_12m": _safe_float(
                previous_twelve["revenue"].sum(), 2
            ),
            "total_revenue_growth_pct": _growth(
                float(last_twelve["revenue"].sum()),
                float(previous_twelve["revenue"].sum()),
            ),
            "avg_monthly_revenue_12m": _safe_float(
                last_twelve["revenue"].mean(), 2
            ),
            "best_month": {
                "month": str(best_month["month"]),
                "label": month_label(str(best_month["month"])),
                "revenue": _safe_float(best_month["revenue"], 2),
            },
            "last_month": {
                "month": str(last_month["month"]),
                "label": month_label(str(last_month["month"])),
                "revenue": _safe_float(last_month["revenue"], 2),
            },
            "last_month_growth_pct": _growth(
                float(last_month["revenue"]), float(previous_month["revenue"])
            ),
            "current_forecast": {
                "month": current_month,
                "label": current_label,
                "value": _safe_float(current_forecast, 2),
                "low": _safe_float(current_low, 2),
                "high": _safe_float(current_high, 2),
            },
            "next_forecast": {
                "month": next_month,
                "label": next_label,
                "value": _safe_float(next_forecast, 2),
                "low": _safe_float(next_low, 2),
                "high": _safe_float(next_high, 2),
            },
            "next_forecast_growth_pct": _growth(next_forecast, current_forecast),
            "growth_probability": growth_probability,
            "growth_probability_current": current_growth_probability,
            "model": {
                "name": str(best["name"]),
                "family": str(best["family"]),
                "r2": best["r2"],
                "mae": best["mae"],
                "rmse": best["rmse"],
            },
        },
        "series": [*actual_series, *forecast_series],
        "categories": category_breakdown,
        "recent_months": recent_months,
        "regression_models": regression_models,
        "classification_models": classification_models,
        "insights": insights,
    }


def compute_analytics() -> dict[str, Any]:
    monthly_rows = load_monthly_sales()
    if len(monthly_rows) < 18:
        raise RuntimeError("Pas assez de données mensuelles pour entraîner les modèles.")

    category_rows = load_category_sales()
    frame = _prepare_frame(monthly_rows)

    regression_frame = frame.dropna(subset=REGRESSION_FEATURES).reset_index(drop=True)
    classification_frame = frame.dropna(
        subset=CLASSIFICATION_FEATURES
    ).reset_index(drop=True)

    regression_split = max(1, len(regression_frame) - TEST_MONTHS)
    regression_train = regression_frame.iloc[:regression_split]
    regression_test = regression_frame.iloc[regression_split:]

    regression_results = _evaluate_regression(
        _regression_specs(),
        regression_train,
        regression_test,
        regression_frame,
        frame,
    )

    best_forecasts = regression_results[0].get("forecast") if regression_results else None
    if not best_forecasts:
        last_revenue = float(frame["revenue"].iloc[-1])
        best_forecasts = [last_revenue * 1.01, last_revenue * 1.01**2]

    classification_split = max(1, len(classification_frame) - TEST_MONTHS)
    classification_train = classification_frame.iloc[:classification_split]
    classification_test = classification_frame.iloc[classification_split:]

    classification_results = _evaluate_classification(
        _classification_specs(),
        classification_train,
        classification_test,
        classification_frame,
        frame,
        [float(value) for value in best_forecasts],
    )

    return _build_response(
        frame,
        category_rows,
        regression_results,
        classification_results,
        len(regression_train),
        len(regression_test),
    )


# ---------------------------------------------------------------------------
# Cache mémoire
# ---------------------------------------------------------------------------

_cache: dict[str, Any] | None = None
_cached_at: datetime | None = None
_cache_lock = threading.Lock()


def get_analytics(force: bool = False) -> dict[str, Any]:
    global _cache, _cached_at

    with _cache_lock:
        now = datetime.now(timezone.utc)
        if (
            not force
            and _cache is not None
            and _cached_at is not None
            and (now - _cached_at).total_seconds() < config.ANALYTICS_CACHE_SECONDS
        ):
            return _cache

        result = compute_analytics()
        _cache = result
        _cached_at = now
        return result
