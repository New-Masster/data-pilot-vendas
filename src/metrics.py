"""Pure and deterministic metrics for completed sales orders."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pandas as pd

COMPLETED_STATUS = "concluido"
CANCELLED_STATUS = "cancelado"
_LEGACY_COLUMNS = {
    "order_id": "pedido_id",
    "customer_id": "cliente_id",
    "quantity": "quantidade",
    "revenue": "receita",
}


def _canonical_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Adapt the existing English CSV schema without changing the caller's frame."""
    sales = df.copy()
    legacy_schema = "pedido_id" not in sales.columns
    if legacy_schema:
        sales = sales.rename(
            columns={
                source: target
                for source, target in _LEGACY_COLUMNS.items()
                if source in sales.columns
            }
        )
        if "status" in sales.columns:
            sales["status"] = sales["status"].replace(
                {"completed": COMPLETED_STATUS, "cancelled": CANCELLED_STATUS, "canceled": CANCELLED_STATUS}
            )
    if "mes" not in sales.columns and "order_date" in sales.columns:
        dates = pd.to_datetime(sales["order_date"], errors="coerce")
        sales["mes"] = dates.dt.to_period("M").astype("string")
    return sales


def _for_category(df: pd.DataFrame, category: str | None) -> pd.DataFrame:
    sales = _canonical_sales(df)
    if category is None or "category" not in sales.columns:
        return sales
    return sales.loc[sales["category"].astype("string").str.casefold() == category.casefold()]


def _decimal_value(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    text = str(value).strip()
    if "," in text and "." not in text:
        text = text.replace(",", ".")
    return Decimal(text)


def _decimal_sum(values: pd.Series) -> Decimal:
    total = Decimal(0)
    for value in values:
        if pd.isna(value):
            continue
        total += _decimal_value(value)
    return total


def completed_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of rows whose status is exactly ``concluido``."""
    sales = _canonical_sales(df)
    return sales.loc[sales["status"] == COMPLETED_STATUS].copy()


def total_revenue(df: pd.DataFrame) -> Decimal:
    """Sum completed-order revenue using exact Decimal conversion."""
    orders = completed_orders(df)
    return _decimal_sum(orders["receita"])


def total_orders(df: pd.DataFrame) -> int:
    """Count distinct completed order IDs."""
    return int(completed_orders(df)["pedido_id"].nunique())


def products_sold(df: pd.DataFrame) -> int:
    """Sum product quantities across completed orders."""
    return int(completed_orders(df)["quantidade"].sum())


def unique_clients(df: pd.DataFrame) -> int:
    """Count distinct completed-order clients."""
    orders = completed_orders(df)
    client_column = "cliente_id" if "cliente_id" in orders.columns else "client_id"
    return int(orders[client_column].nunique())


def average_ticket_value(df: pd.DataFrame) -> Decimal:
    """Return exact average revenue per distinct completed order."""
    order_count = total_orders(df)
    if order_count == 0:
        return Decimal(0)
    return total_revenue(df) / order_count


def cancellation_rate(df: pd.DataFrame) -> float:
    """Return canceled distinct orders as a percentage of all distinct orders."""
    sales = _canonical_sales(df)
    total = sales["pedido_id"].nunique()
    if total == 0:
        return 0.0
    cancelled = sales.loc[sales["status"] == CANCELLED_STATUS, "pedido_id"].nunique()
    return float(cancelled / total * 100)


def monthly_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Group completed-order revenue by month and sort chronologically."""
    orders = completed_orders(df)
    if orders.empty:
        return pd.DataFrame(
            {
                "mes": pd.Series(dtype="string"),
                "receita": pd.Series(dtype="object"),
            }
        )
    revenue_by_month = (
        orders.assign(receita=orders["receita"].map(_decimal_value))
        .groupby("mes", as_index=False)
        .agg(receita=("receita", lambda values: sum(values, Decimal(0))))
        .sort_values("mes", ignore_index=True)
    )
    return revenue_by_month


def average_ticket(df: pd.DataFrame, category: str | None = None) -> Decimal:
    """Backward-compatible category-aware alias for average ticket value."""
    return average_ticket_value(_for_category(df, category))


def unique_customers(df: pd.DataFrame, category: str | None = None) -> int:
    """Backward-compatible category-aware alias for unique clients."""
    return unique_clients(_for_category(df, category))


def average_revenue_per_customer(df: pd.DataFrame, category: str | None = None) -> Decimal:
    """Return completed revenue per distinct client, or zero when there are none."""
    selected = _for_category(df, category)
    clients = unique_clients(selected)
    return total_revenue(selected) / clients if clients else Decimal(0)
