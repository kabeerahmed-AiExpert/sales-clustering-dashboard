"""
Data Loader — CSV/Excel ingestion with validation and caching.
"""

import streamlit as st
import pandas as pd
from pathlib import Path

# Columns the app can work with (flexible — only some are required)
REQUIRED_COLUMNS = {"Sales", "Profit"}
EXPECTED_COLUMNS = {
    "Order_ID", "Customer_ID", "Customer_Name", "Product",
    "Category", "Sub_Category", "Region", "City", "State",
    "Order_Date", "Ship_Date", "Quantity", "Unit_Price",
    "Sales", "Discount", "Profit",
}


@st.cache_data(show_spinner=False)
def load_data(file) -> pd.DataFrame:
    """
    Load a CSV or Excel file into a DataFrame.

    Parameters
    ----------
    file : UploadedFile
        Streamlit uploaded file object.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    ValueError
        If required columns are missing or the file format is unsupported.
    """
    name = file.name.lower()

    # --- Read file ---
    if name.endswith(".csv"):
        for enc in ("utf-8", "latin1", "cp1252"):
            try:
                file.seek(0)
                df = pd.read_csv(file, encoding=enc)
                break
            except (UnicodeDecodeError, Exception):
                continue
        else:
            raise ValueError(
                "Could not decode the CSV file. Please re-save it as UTF-8."
            )
    elif name.endswith((".xlsx", ".xls")):
        file.seek(0)
        df = pd.read_excel(file, engine="openpyxl")
    else:
        raise ValueError(
            "Unsupported file format. Please upload a **.csv** or **.xlsx** file."
        )

    # --- Column name cleanup ---
    df.columns = df.columns.str.strip()

    # --- Validate required columns ---
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: **{', '.join(sorted(missing))}**. "
            f"Your file has: {', '.join(df.columns.tolist()[:15])}…"
        )

    # --- Parse date columns if present ---
    for col in ("Order_Date", "Ship_Date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # --- Coerce numeric columns ---
    numeric_candidates = [
        "Sales", "Profit", "Quantity", "Unit_Price", "Discount",
    ]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def load_sample_data() -> pd.DataFrame:
    """Load the bundled sample dataset."""
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"
    if not sample_path.exists():
        raise FileNotFoundError("Sample dataset not found. Regenerate data/sample_sales.csv.")
    return pd.read_csv(sample_path, parse_dates=["Order_Date", "Ship_Date"])


def get_data_summary(df: pd.DataFrame) -> dict:
    """Return quick summary statistics for the overview panel."""
    summary = {
        "records": len(df),
        "customers": df["Customer_ID"].nunique() if "Customer_ID" in df.columns else "N/A",
        "total_sales": df["Sales"].sum() if "Sales" in df.columns else 0,
        "total_profit": df["Profit"].sum() if "Profit" in df.columns else 0,
        "avg_order_value": df["Sales"].mean() if "Sales" in df.columns else 0,
        "profit_margin": (
            (df["Profit"].sum() / df["Sales"].sum() * 100)
            if "Sales" in df.columns and df["Sales"].sum() != 0
            else 0
        ),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }
    return summary
