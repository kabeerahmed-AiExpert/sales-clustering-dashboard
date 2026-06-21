"""
Feature Engineering — Business metrics and RFM analysis.
"""

import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived business metrics to the dataframe.

    New columns (when source columns exist):
        Total_Sales, Profit_Margin, Avg_Order_Value (per customer),
        Customer_Frequency, Recency_Days
    """
    df = df.copy()

    # Total Sales = Quantity × Unit_Price (if Unit_Price exists; else use Sales)
    if "Quantity" in df.columns and "Unit_Price" in df.columns:
        df["Total_Sales"] = df["Quantity"] * df["Unit_Price"]
    elif "Sales" in df.columns:
        df["Total_Sales"] = df["Sales"]

    # Profit Margin (%) — safe division
    if "Profit" in df.columns and "Sales" in df.columns:
        df["Profit_Margin"] = np.where(
            df["Sales"] != 0,
            (df["Profit"] / df["Sales"]) * 100,
            0.0,
        )

    # Discount Impact
    if "Discount" in df.columns and "Sales" in df.columns:
        df["Discount_Impact"] = df["Discount"] * df["Sales"]

    return df


def compute_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-customer features for clustering.

    Returns a DataFrame indexed by Customer_ID with:
        Total_Sales, Total_Profit, Avg_Order_Value, Order_Count,
        Avg_Quantity, Avg_Discount, Profit_Margin, Recency_Days, Frequency
    """
    if "Customer_ID" not in df.columns:
        raise KeyError("Column 'Customer_ID' is required for customer-level features.")

    agg = {}

    if "Sales" in df.columns:
        agg["Sales"] = [("Total_Sales", "sum"), ("Avg_Order_Value", "mean")]
    if "Profit" in df.columns:
        agg["Profit"] = [("Total_Profit", "sum")]
    if "Quantity" in df.columns:
        agg["Quantity"] = [("Avg_Quantity", "mean"), ("Total_Quantity", "sum")]
    if "Discount" in df.columns:
        agg["Discount"] = [("Avg_Discount", "mean")]
    if "Order_ID" in df.columns:
        agg["Order_ID"] = [("Order_Count", "nunique")]

    # Flatten MultiIndex aggregation
    records = []
    for cust_id, grp in df.groupby("Customer_ID"):
        row = {"Customer_ID": cust_id}
        if "Sales" in grp.columns:
            row["Total_Sales"] = grp["Sales"].sum()
            row["Avg_Order_Value"] = grp["Sales"].mean()
        if "Profit" in grp.columns:
            row["Total_Profit"] = grp["Profit"].sum()
        if "Quantity" in grp.columns:
            row["Avg_Quantity"] = grp["Quantity"].mean()
            row["Total_Quantity"] = grp["Quantity"].sum()
        if "Discount" in grp.columns:
            row["Avg_Discount"] = grp["Discount"].mean()
        if "Order_ID" in grp.columns:
            row["Order_Count"] = grp["Order_ID"].nunique()
        else:
            row["Order_Count"] = len(grp)

        # Profit Margin
        total_s = row.get("Total_Sales", 0)
        row["Profit_Margin"] = (
            (row.get("Total_Profit", 0) / total_s * 100) if total_s != 0 else 0.0
        )

        # Recency — days since last order
        if "Order_Date" in grp.columns:
            latest = grp["Order_Date"].max()
            if pd.notna(latest):
                ref_date = df["Order_Date"].max()
                row["Recency_Days"] = (ref_date - latest).days
            else:
                row["Recency_Days"] = np.nan
        records.append(row)

    cust_df = pd.DataFrame(records)
    cust_df["Frequency"] = cust_df.get("Order_Count", 1)
    return cust_df


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classic RFM segmentation.

    Requires: Customer_ID, Order_Date, Sales.
    Returns DataFrame with R, F, M scores (1-5) and RFM_Segment.
    """
    required = {"Customer_ID", "Order_Date", "Sales"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"RFM requires columns: {missing}")

    ref_date = df["Order_Date"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("Customer_ID").agg(
        Recency=("Order_Date", lambda x: (ref_date - x.max()).days),
        Frequency=("Order_ID", "nunique") if "Order_ID" in df.columns else ("Sales", "count"),
        Monetary=("Sales", "sum"),
    ).reset_index()

    # Score 1–5 using quantiles
    for col, ascending in [("Recency", True), ("Frequency", False), ("Monetary", False)]:
        label = f"{col[0]}_Score"
        try:
            rfm[label] = pd.qcut(rfm[col], q=5, labels=[5, 4, 3, 2, 1] if ascending else [1, 2, 3, 4, 5], duplicates="drop")
            rfm[label] = rfm[label].astype(int)
        except ValueError:
            rfm[label] = 3  # fallback if too few unique values

    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]

    # Segment labels
    def _segment(row):
        total = row["RFM_Score"]
        if total >= 13:
            return "Champions"
        elif total >= 10:
            return "Loyal Customers"
        elif total >= 7:
            return "Potential Loyalists"
        elif total >= 5:
            return "At Risk"
        else:
            return "Hibernating"

    rfm["RFM_Segment"] = rfm.apply(_segment, axis=1)
    return rfm
