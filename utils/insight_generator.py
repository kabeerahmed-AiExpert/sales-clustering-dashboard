"""
Insight Generator — Auto-generate natural language business insights from clusters.
"""

import pandas as pd
import numpy as np


def generate_insights(
    df: pd.DataFrame,
    cluster_col: str,
    sales_col: str = "Total_Sales",
    profit_col: str = "Total_Profit",
    frequency_col: str = "Frequency",
) -> list[dict]:
    """
    Generate a list of natural-language insight dicts.

    Each dict has: icon, text, category
    """
    insights = []
    total_sales = df[sales_col].sum()
    total_profit = df[profit_col].sum() if profit_col in df.columns else None
    n_clusters = df[cluster_col].nunique()

    # ─── Revenue contribution per cluster ───
    for cid in sorted(df[cluster_col].unique()):
        grp = df[df[cluster_col] == cid]
        pct = grp[sales_col].sum() / total_sales * 100 if total_sales else 0
        insights.append({
            "icon": "💰",
            "text": f"Cluster {cid} contributes **{pct:.1f}%** of total revenue "
                    f"(${grp[sales_col].sum():,.0f}).",
            "category": "Revenue",
        })

    # ─── Largest vs smallest cluster ───
    sizes = df[cluster_col].value_counts()
    largest = sizes.idxmax()
    smallest = sizes.idxmin()
    insights.append({
        "icon": "📊",
        "text": f"Cluster {largest} is the **largest** segment with "
                f"**{sizes[largest]:,}** customers ({sizes[largest]/len(df)*100:.1f}%), "
                f"while Cluster {smallest} is the smallest with **{sizes[smallest]:,}** "
                f"({sizes[smallest]/len(df)*100:.1f}%).",
        "category": "Distribution",
    })

    # ─── Profit margin insights ───
    if profit_col in df.columns:
        cluster_margins = df.groupby(cluster_col).apply(
            lambda g: (g[profit_col].sum() / g[sales_col].sum() * 100)
            if g[sales_col].sum() != 0 else 0
        )
        best_margin_cluster = cluster_margins.idxmax()
        worst_margin_cluster = cluster_margins.idxmin()
        insights.append({
            "icon": "📈",
            "text": f"Cluster {best_margin_cluster} has the **highest profit margin** "
                    f"at **{cluster_margins[best_margin_cluster]:.1f}%**, "
                    f"while Cluster {worst_margin_cluster} has the lowest at "
                    f"**{cluster_margins[worst_margin_cluster]:.1f}%**.",
            "category": "Profitability",
        })

    # ─── Frequency insights ───
    if frequency_col in df.columns:
        avg_freq = df.groupby(cluster_col)[frequency_col].mean()
        most_frequent = avg_freq.idxmax()
        least_frequent = avg_freq.idxmin()
        ratio = avg_freq[most_frequent] / avg_freq[least_frequent] if avg_freq[least_frequent] > 0 else 0
        if ratio > 1.5:
            insights.append({
                "icon": "🔄",
                "text": f"Customers in Cluster {most_frequent} purchase "
                        f"**{ratio:.1f}× more frequently** than Cluster {least_frequent}.",
                "category": "Behavior",
            })

    # ─── Average order value ───
    if "Avg_Order_Value" in df.columns:
        aov = df.groupby(cluster_col)["Avg_Order_Value"].mean()
        highest_aov = aov.idxmax()
        insights.append({
            "icon": "🛒",
            "text": f"Cluster {highest_aov} has the **highest average order value** "
                    f"at **${aov[highest_aov]:,.2f}**.",
            "category": "Spending",
        })

    # ─── Recency ───
    if "Recency_Days" in df.columns:
        rec = df.groupby(cluster_col)["Recency_Days"].mean()
        most_recent = rec.idxmin()
        least_recent = rec.idxmax()
        if rec[least_recent] > 60:
            insights.append({
                "icon": "⏰",
                "text": f"Cluster {least_recent} hasn't purchased in an average of "
                        f"**{rec[least_recent]:.0f} days** — these are **at-risk** customers "
                        f"needing re-engagement.",
                "category": "Recency",
            })

    # ─── Overall summary ───
    insights.append({
        "icon": "🎯",
        "text": f"The data was segmented into **{n_clusters} clusters** across "
                f"**{len(df):,}** customers, revealing distinct behavioral patterns "
                f"for targeted marketing.",
        "category": "Summary",
    })

    return insights
