"""ETL pipeline for the Data Pilot sales dataset."""

from __future__ import annotations

import os
import random
import unicodedata
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT_DIR / "data" / "sales.csv"
PROCESSED_PATH = ROOT_DIR / "data_processed" / "sales_clean.csv"

SYNTHETIC_CATEGORIES = ("Eletrônicos", "Casa", "Moda", "Esportes", "Beleza")
COLUMN_ALIASES = {
    "order_id": "pedido_id",
    "order_date": "data",
    "customer_id": "cliente_id",
    "quantity": "quantidade",
    "unit_price": "preco_unitario",
    "revenue": "receita",
}
STATUS_ALIASES = {
    "concluido": "concluido",
    "concluida": "concluido",
    "completed": "concluido",
    "entregue": "concluido",
    "cancelado": "cancelado",
    "cancelada": "cancelado",
    "cancelled": "cancelado",
    "canceled": "cancelado",
    "pendente": "pendente",
    "pending": "pendente",
    "processando": "pendente",
}


def _generate_synthetic_sales(path: Path = SOURCE_PATH) -> None:
    """Create a reproducible sample dataset when explicitly requested."""
    randomizer = random.Random(2025)
    customers = [f"C{number:04d}" for number in range(1, 61)]
    prices = {
        "Eletrônicos": (120.0, 2400.0),
        "Casa": (25.0, 900.0),
        "Moda": (35.0, 480.0),
        "Esportes": (45.0, 750.0),
        "Beleza": (18.0, 320.0),
    }
    first_day = date(2025, 1, 1)
    rows = []
    for number in range(1, 181):
        category = randomizer.choice(SYNTHETIC_CATEGORIES)
        low, high = prices[category]
        rows.append(
            {
                "order_id": f"V{number:05d}",
                "order_date": (
                    first_day + timedelta(days=randomizer.randrange(365))
                ).isoformat(),
                "customer_id": randomizer.choice(customers),
                "category": category,
                "quantity": randomizer.randint(1, 4),
                "unit_price": round(randomizer.uniform(low, high), 2),
                "status": randomizer.choices(
                    ("completed", "cancelled", "pending"),
                    weights=(0.78, 0.12, 0.10),
                )[0],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def _parse_dates(values: pd.Series) -> pd.Series:
    """Parse mixed date formats consistently on pandas versions supporting it."""
    try:
        return pd.to_datetime(values, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(values, errors="coerce")


def _numeric_values(values: pd.Series) -> pd.Series:
    """Convert numeric values, including Portuguese decimal strings, safely."""
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_numeric(values, errors="coerce")

    text = values.astype("string").str.strip()
    has_comma = text.str.contains(",", regex=False, na=False)
    has_dot = text.str.contains(".", regex=False, na=False)
    brazilian_format = has_comma & has_dot
    text.loc[brazilian_format] = (
        text.loc[brazilian_format].str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    )
    decimal_comma = has_comma & ~has_dot
    text.loc[decimal_comma] = text.loc[decimal_comma].str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce")


def _normalize_status(values: pd.Series) -> pd.Series:
    normalized = values.astype("string").str.strip().str.lower()
    ascii_status = normalized.map(
        lambda value: (
            unicodedata.normalize("NFKD", value)
            .encode("ascii", errors="ignore")
            .decode("ascii")
            if pd.notna(value)
            else value
        )
    )
    return ascii_status.map(STATUS_ALIASES).fillna(ascii_status)


def preprocess_sales(
    source_path: Path = SOURCE_PATH,
    processed_path: Path = PROCESSED_PATH,
    *,
    generate_sample: bool = False,
) -> pd.DataFrame:
    """Extract, transform, and load sales data into the localized clean CSV."""
    source_path = Path(source_path)
    processed_path = Path(processed_path)
    if not source_path.exists():
        if generate_sample:
            _generate_synthetic_sales(source_path)
        else:
            raise FileNotFoundError(
                f"Ficheiro de vendas não encontrado: {source_path}. "
                "Passe generate_sample=True para criar uma amostra sintética."
            )

    # Extract
    sales = pd.read_csv(source_path)
    print("Diagnóstico inicial — primeiras linhas:")
    print(sales.head())
    print(f"Shape: {sales.shape}")
    print(f"Tipos de dados:\n{sales.dtypes}")
    print("-" * 60)

    # Transform
    sales = sales.rename(
        columns={
            source: target
            for source, target in COLUMN_ALIASES.items()
            if source in sales.columns and target not in sales.columns
        }
    )
    required_columns = {
        "pedido_id",
        "data",
        "cliente_id",
        "quantidade",
        "preco_unitario",
        "status",
    }
    missing_columns = required_columns.difference(sales.columns)
    if missing_columns:
        raise ValueError(
            "Colunas obrigatórias ausentes em "
            f"{source_path}: {', '.join(sorted(missing_columns))}"
        )

    sales["data"] = _parse_dates(sales["data"])
    sales["mes"] = sales["data"].dt.to_period("M").astype("string")
    sales["status"] = _normalize_status(sales["status"])
    sales = sales.drop_duplicates().copy()
    sales["quantidade"] = _numeric_values(sales["quantidade"])
    sales["preco_unitario"] = _numeric_values(sales["preco_unitario"])
    sales["receita"] = pd.Series(
        [
            Decimal(str(quantity)) * Decimal(str(unit_price))
            if pd.notna(quantity) and pd.notna(unit_price)
            else Decimal("NaN")
            for quantity, unit_price in zip(sales["quantidade"], sales["preco_unitario"])
        ],
        index=sales.index,
        dtype="object",
    )

    # Load
    os.makedirs(processed_path.parent, exist_ok=True)
    sales.to_csv(processed_path, index=False, decimal=",", sep=";")
    print(f"ETL concluído. Dados limpos gravados em: {processed_path}")
    return pd.read_csv(processed_path, sep=";", decimal=",")


def load_processed_sales(processed_path: Path = PROCESSED_PATH) -> pd.DataFrame:
    """Load a processed CSV, preserving compatibility with old and new schemas."""
    processed_path = Path(processed_path)
    if not processed_path.exists():
        return preprocess_sales(processed_path=processed_path)
    sales = pd.read_csv(processed_path, sep=";", decimal=",")
    date_column = "data" if "data" in sales.columns else "order_date"
    if date_column in sales.columns:
        sales[date_column] = _parse_dates(sales[date_column])
    return sales
