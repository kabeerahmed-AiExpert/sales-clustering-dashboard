"""
Cluster Profiler — Profile clusters and assign business labels.
"""

import pandas as pd
import numpy as np


# ─── Business label templates keyed by dominant trait ───
_SEGMENT_TEMPLATES = {
    "high_sales_high_profit": {
        "label": "🏆 VIP Customers",
        "meaning": "High Sales + High Profit",
        "recommendation": "Invest in loyalty programs, exclusive offers, and dedicated account management.",
        "priority": "high",
    },
    "high_sales_low_profit": {
        "label": "🔖 Discount Seekers",
        "meaning": "High Volume + Low Margins",
        "recommendation": "Review discount policies, offer bundle deals to improve margins, and limit deep discounts.",
        "priority": "medium",
    },
    "low_sales_high_profit": {
        "label": "🌱 Growth Potential",
        "meaning": "Low Volume + High Margins",
        "recommendation": "Increase engagement via targeted marketing, cross-sell premium products.",
        "priority": "medium",
    },
    "low_sales_low_profit": {
        "label": "⚠️ At-Risk Customers",
        "meaning": "Low Engagement + Low Profitability",
        "recommendation": "Launch retention campaigns, win-back offers, or consider deprioritising.",
        "priority": "high",
    },
    "moderate": {
        "label": "📊 Average Performers",
        "meaning": "Moderate Sales + Moderate Profit",
        "recommendation": "Nurture with regular promotions and upselling to move them up.",
        "priority": "low",
    },
}


def profile_clusters(
    df: pd.DataFrame,
    cluster_col: str,
    features: list[str],
) -> pd.DataFrame:
    """
    Compute per-cluster statistics.

    Returns a DataFrame with cluster as index and feature-level stats.
    """
    stats = df.groupby(cluster_col)[features].agg(["mean", "median", "std", "count"])
    stats.columns = ["_".join(col).strip() for col in stats.columns.values]

    # Add percentage of total
    total = len(df)
    count_col = f"{features[0]}_count"
    if count_col in stats.columns:
        stats["pct_of_total"] = (stats[count_col] / total * 100).round(1)

    return stats


def label_clusters(
    df: pd.DataFrame,
    cluster_col: str,
    sales_col: str = "Total_Sales",
    profit_col: str = "Total_Profit",
) -> dict[int, dict]:
    """
    Auto-assign business labels based on cluster centroids.

    Returns {cluster_id: {label, meaning, recommendation, priority}}
    """
    centroids = df.groupby(cluster_col).agg({
        sales_col: "mean",
        profit_col: "mean",
    })

    overall_sales = df[sales_col].mean()
    overall_profit = df[profit_col].mean()

    labels = {}
    for cluster_id, row in centroids.iterrows():
        high_sales = row[sales_col] >= overall_sales
        high_profit = row[profit_col] >= overall_profit

        if high_sales and high_profit:
            key = "high_sales_high_profit"
        elif high_sales and not high_profit:
            key = "high_sales_low_profit"
        elif not high_sales and high_profit:
            key = "low_sales_high_profit"
        else:
            # Check if it's close to average
            sales_ratio = row[sales_col] / overall_sales if overall_sales != 0 else 0
            profit_ratio = row[profit_col] / overall_profit if overall_profit != 0 else 0
            if 0.7 <= sales_ratio <= 1.3 and 0.7 <= profit_ratio <= 1.3:
                key = "moderate"
            else:
                key = "low_sales_low_profit"

        labels[cluster_id] = {
            **_SEGMENT_TEMPLATES[key],
            "cluster_id": cluster_id,
            "avg_sales": float(row[sales_col]),
            "avg_profit": float(row[profit_col]),
        }

    return labels


def get_cluster_comparison(
    df: pd.DataFrame,
    cluster_col: str,
    features: list[str],
) -> pd.DataFrame:
    """
    Build a side-by-side comparison table of cluster means.
    Suitable for radar charts.
    """
    comp = df.groupby(cluster_col)[features].mean()
    return comp.round(2)
