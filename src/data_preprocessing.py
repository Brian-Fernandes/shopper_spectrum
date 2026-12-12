"""Data loading, cleaning, and exploratory analysis utilities for retail transactions."""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def load_transactions(filepath: str | Path, encoding: str = "ISO-8859-1") -> pd.DataFrame:
    """Load raw transaction records from a CSV or Excel file."""
    path = Path(filepath)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, encoding=encoding)


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw e-commerce transactions according to project quality rules.

    Removes missing customer IDs, cancelled orders ('C' prefix), non-positive
    quantities/unit prices, invalid timestamps/descriptions, and duplicate rows.
    """
    cleaned = df.copy()

    cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype(str).str.strip()
    cleaned["StockCode"] = cleaned["StockCode"].astype(str).str.strip()
    cleaned["Description"] = cleaned["Description"].fillna("").astype(str).str.strip()
    cleaned["Country"] = cleaned["Country"].fillna("Unknown").astype(str).str.strip()

    cleaned["Quantity"] = pd.to_numeric(cleaned["Quantity"], errors="coerce")
    cleaned["UnitPrice"] = pd.to_numeric(cleaned["UnitPrice"], errors="coerce")
    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"], errors="coerce")

    cleaned = cleaned.dropna(subset=["CustomerID", "Quantity", "UnitPrice", "InvoiceDate"])
    cleaned = cleaned[
        (~cleaned["InvoiceNo"].str.startswith("C"))
        & (cleaned["Quantity"] > 0)
        & (cleaned["UnitPrice"] > 0)
        & (cleaned["Description"] != "")
    ]

    cleaned = cleaned.drop_duplicates().copy()
    cleaned["CustomerID"] = cleaned["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True)
    cleaned["TotalAmount"] = cleaned["Quantity"] * cleaned["UnitPrice"]
    cleaned["YearMonth"] = cleaned["InvoiceDate"].dt.to_period("M").astype(str)

    return cleaned.reset_index(drop=True)


def compute_eda_tables(df_clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Generate core summary tables for Exploratory Data Analysis (EDA)."""
    by_country = (
        df_clean.groupby("Country", as_index=False)
        .agg(
            transactions=("InvoiceNo", "nunique"),
            line_items=("InvoiceNo", "count"),
            customers=("CustomerID", "nunique"),
            revenue=("TotalAmount", "sum"),
        )
        .sort_values("revenue", ascending=False)
    )

    top_products = (
        df_clean.groupby(["StockCode", "Description"], as_index=False)
        .agg(
            total_quantity=("Quantity", "sum"),
            total_revenue=("TotalAmount", "sum"),
            orders=("InvoiceNo", "nunique"),
        )
        .sort_values("total_quantity", ascending=False)
    )

    monthly_trends = (
        df_clean.groupby("YearMonth", as_index=False)
        .agg(
            orders=("InvoiceNo", "nunique"),
            active_customers=("CustomerID", "nunique"),
            revenue=("TotalAmount", "sum"),
        )
        .sort_values("YearMonth")
    )

    return {
        "by_country": by_country,
        "top_products": top_products,
        "monthly_trends": monthly_trends,
    }


def run_preprocessing_pipeline(
    raw_path: str | Path, processed_dir: str | Path = "data/processed"
) -> Tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Execute full data loading, cleaning, EDA aggregation, and processed export."""
    raw_df = load_transactions(raw_path)
    clean_df = clean_transactions(raw_df)
    eda_tables = compute_eda_tables(clean_df)

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(out_dir / "cleaned_transactions.parquet", index=False)

    return clean_df, eda_tables