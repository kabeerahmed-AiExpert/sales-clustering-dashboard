"""
Data Cleaner — Handle missing values, duplicates, outliers, and type issues.
"""

import pandas as pd
import numpy as np


def clean_data(
    df: pd.DataFrame,
    remove_duplicates: bool = True,
    handle_missing: str = "drop",       # "drop", "fill_mean", "fill_median", "fill_zero"
    fix_negative_qty: bool = True,
    remove_outliers: bool = False,
    outlier_method: str = "iqr",         # "iqr" or "zscore"
    outlier_cols: list | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Run the full cleaning pipeline.

    Returns
    -------
    (cleaned_df, report)
        report is a dict summarising what was changed.
    """
    report: dict = {
        "original_rows": len(df),
        "duplicates_removed": 0,
        "missing_handled": 0,
        "negative_qty_fixed": 0,
        "outliers_removed": 0,
        "type_coercions": [],
    }

    df = df.copy()

    # 1 — Duplicates
    if remove_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        report["duplicates_removed"] = before - len(df)

    # 2 — Missing values
    total_missing = int(df.isnull().sum().sum())
    report["missing_handled"] = total_missing
    if total_missing > 0:
        numeric_cols = df.select_dtypes(include="number").columns
        non_numeric_cols = df.select_dtypes(exclude="number").columns

        if handle_missing == "drop":
            df = df.dropna()
        elif handle_missing == "fill_mean":
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
            df[non_numeric_cols] = df[non_numeric_cols].fillna("Unknown")
        elif handle_missing == "fill_median":
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
            df[non_numeric_cols] = df[non_numeric_cols].fillna("Unknown")
        elif handle_missing == "fill_zero":
            df[numeric_cols] = df[numeric_cols].fillna(0)
            df[non_numeric_cols] = df[non_numeric_cols].fillna("Unknown")

    # 3 — Negative quantities
    if fix_negative_qty and "Quantity" in df.columns:
        negs = (df["Quantity"] < 0).sum()
        df["Quantity"] = df["Quantity"].abs()
        report["negative_qty_fixed"] = int(negs)

    # 4 — Type coercions
    for col in ("Sales", "Profit", "Quantity", "Unit_Price", "Discount"):
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce")
            report["type_coercions"].append(col)

    # 5 — Outlier removal
    if remove_outliers and outlier_cols:
        before = len(df)
        if outlier_method == "iqr":
            df = _remove_outliers_iqr(df, outlier_cols)
        else:
            df = _remove_outliers_zscore(df, outlier_cols)
        report["outliers_removed"] = before - len(df)

    report["final_rows"] = len(df)
    return df, report


# ----- Outlier helpers -----

def _remove_outliers_iqr(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Remove rows outside 1.5×IQR for specified columns."""
    mask = pd.Series(True, index=df.index)
    for col in cols:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask &= df[col].between(lower, upper)
    return df[mask].reset_index(drop=True)


def _remove_outliers_zscore(df: pd.DataFrame, cols: list, threshold: float = 3.0) -> pd.DataFrame:
    """Remove rows with |z-score| > threshold for specified columns."""
    mask = pd.Series(True, index=df.index)
    for col in cols:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        mean = df[col].mean()
        std = df[col].std()
        if std == 0:
            continue
        z = ((df[col] - mean) / std).abs()
        mask &= z <= threshold
    return df[mask].reset_index(drop=True)
