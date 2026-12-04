"""Accès à la base SQLite et génération du jeu de données de démonstration."""

from __future__ import annotations

import calendar
import random
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

from .config import DATABASE_PATH

CATEGORIES: list[tuple[str, float]] = [
    ("Électronique", 0.38),
    ("Maison", 0.27),
    ("Mode", 0.21),
    ("Sport", 0.14),
]

# Facteurs saisonniers (janvier -> décembre) : creux en début d'année,
# pic en fin d'année.
SEASONALITY = [0.84, 0.86, 0.94, 0.98, 1.00, 0.97, 0.92, 0.90, 1.01, 1.04, 1.12, 1.24]
MONTHS_IN_DEMO = 48


def _connect() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS monthly_sales (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                month TEXT NOT NULL UNIQUE,
                revenue REAL NOT NULL,
                orders INTEGER NOT NULL,
                new_customers INTEGER NOT NULL,
                marketing_spend REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS category_sales (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                month TEXT NOT NULL,
                category TEXT NOT NULL,
                revenue REAL NOT NULL,
                UNIQUE (month, category)
            );

            CREATE INDEX IF NOT EXISTS idx_category_month
                ON category_sales (month);
            """
        )


def add_months(value: date, months: int) -> date:
    """Décale une date au premier jour du mois demandé."""
    month_index = value.month - 1 + months
    year = value.year + month_index // 12
    month = month_index % 12 + 1
    return date(year, month, 1)


def previous_month(today: date | None = None) -> date:
    current = (today or date.today()).replace(day=1)
    return add_months(current, -1)


def month_key(value: date) -> str:
    return value.strftime("%Y-%m")


def month_label(month: str) -> str:
    """Libellé français stable, sans dépendre de la locale du système."""
    french_months = [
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
    year, month_number = month.split("-")
    return f"{french_months[int(month_number) - 1]} {year}"


def _last_seeded_month(connection: sqlite3.Connection) -> str | None:
    row = connection.execute("SELECT MAX(month) AS month FROM monthly_sales").fetchone()
    return row["month"] if row and row["month"] else None


def _generate_rows() -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Génère 48 mois de ventes réalistes et reproductibles."""
    rng = random.Random(2026)
    end = previous_month()
    start = add_months(end, -(MONTHS_IN_DEMO - 1))

    monthly_rows: list[tuple[Any, ...]] = []
    category_rows: list[tuple[Any, ...]] = []

    base_revenue = 168_000.0

    for index in range(MONTHS_IN_DEMO):
        current = add_months(start, index)
        month = month_key(current)

        trend = base_revenue * (1.0115**index)
        season = SEASONALITY[current.month - 1]
        noise = rng.gauss(1.0, 0.025)
        revenue = trend * season * noise

        # Petit ralentissement récent pour rendre l'analyse et la prévision
        # plus intéressantes, sans casser la tendance de fond.
        if index >= MONTHS_IN_DEMO - 3:
            revenue *= 0.98

        revenue = round(max(revenue, 40_000), -2)
        average_basket = 92 + rng.uniform(-7, 9)
        orders = max(120, round(revenue / average_basket))
        new_customers = max(10, round(orders * (0.15 + rng.uniform(-0.02, 0.025))))
        marketing_spend = round(revenue * (0.055 + rng.uniform(-0.008, 0.012)), 2)

        monthly_rows.append(
            (month, revenue, orders, new_customers, marketing_spend)
        )

        weights: list[float] = []
        for _, share in CATEGORIES:
            weights.append(max(0.05, share + rng.uniform(-0.018, 0.018)))
        total_weight = sum(weights)

        remaining = revenue
        for position, ((category, _), weight) in enumerate(zip(CATEGORIES, weights)):
            if position == len(CATEGORIES) - 1:
                category_revenue = round(remaining, 2)
            else:
                category_revenue = round(revenue * (weight / total_weight), 2)
                remaining -= category_revenue
            category_rows.append((month, category, category_revenue))

    return monthly_rows, category_rows


def seed_database(force: bool = False) -> None:
    """Initialise la base avec 48 mois, ou la régénère si elle est périmée."""
    init_db()
    expected_last = month_key(previous_month())

    with _connect() as connection:
        last = _last_seeded_month(connection)
        if not force and last == expected_last:
            return

        connection.execute("DELETE FROM category_sales")
        connection.execute("DELETE FROM monthly_sales")

        monthly_rows, category_rows = _generate_rows()
        connection.executemany(
            """
            INSERT INTO monthly_sales
                (month, revenue, orders, new_customers, marketing_spend)
            VALUES (?, ?, ?, ?, ?)
            """,
            monthly_rows,
        )
        connection.executemany(
            "INSERT INTO category_sales (month, category, revenue) VALUES (?, ?, ?)",
            category_rows,
        )


def load_monthly_sales() -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT month, revenue, orders, new_customers, marketing_spend
            FROM monthly_sales
            ORDER BY month
            """
        ).fetchall()
    return [dict(row) for row in rows]


def load_category_sales() -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT month, category, revenue
            FROM category_sales
            ORDER BY month, category
            """
        ).fetchall()
    return [dict(row) for row in rows]


def database_summary() -> dict[str, Any]:
    with _connect() as connection:
        sales = connection.execute(
            "SELECT COUNT(*) AS count, MIN(month) AS first, MAX(month) AS last FROM monthly_sales"
        ).fetchone()
        categories = connection.execute(
            "SELECT COUNT(DISTINCT category) AS count FROM category_sales"
        ).fetchone()
    return {
        "months": int(sales["count"] or 0),
        "first_month": sales["first"],
        "last_month": sales["last"],
        "categories": int(categories["count"] or 0),
        "path": str(Path(DATABASE_PATH)),
    }
