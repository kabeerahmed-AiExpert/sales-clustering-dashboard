"""
📈 EDA — Exploratory Data Analysis with interactive Plotly charts.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

st.set_page_config(page_title="EDA | Sales Clustering", page_icon="📈", layout="wide")

css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

st.markdown(
    '<h1 style="background: linear-gradient(135deg, #8b5cf6, #06b6d4); '
    '-webkit-background-clip: text; -webkit-text-fill-color: transparent; '
    'font-weight: 800;">📈 Exploratory Data Analysis</h1>',
    unsafe_allow_html=True,
)

# Check data
if "df" not in st.session_state or st.session_state.df is None:
    st.warning("⚠️ No dataset loaded. Go to **📁 Data Explorer** to upload one.")
    st.stop()

df = st.session_state.df

# ─── 1. Sales Trends ───
st.markdown('<div class="section-header">📆 Sales Trends</div>', unsafe_allow_html=True)

if "Order_Date" in df.columns:
    freq = st.radio("Aggregate by", ["Monthly", "Weekly", "Daily"], horizontal=True, key="trend_freq")
    freq_map = {"Monthly": "ME", "Weekly": "W", "Daily": "D"}

    trend = (
        df.set_index("Order_Date")
        .resample(freq_map[freq])["Sales"]
        .sum()
        .reset_index()
    )
    trend.columns = ["Date", "Sales"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=trend["Date"], y=trend["Sales"],
        mode="lines+markers",
        line=dict(color="#8b5cf6", width=2.5),
        marker=dict(size=4, color="#06b6d4"),
        fill="tozeroy",
        fillcolor="rgba(139, 92, 246, 0.1)",
        name="Sales",
    ))

    # Add moving average
    if len(trend) > 6:
        trend["MA"] = trend["Sales"].rolling(window=4, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=trend["Date"], y=trend["MA"],
            mode="lines",
            line=dict(color="#f59e0b", width=2, dash="dash"),
            name="Moving Avg",
        ))

    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=400,
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(orientation="h", y=-0.12),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.caption("Order_Date column not found — skipping trends.")

st.markdown("---")

# ─── 2. Category Analysis ───
col_cat, col_sub = st.columns(2)

with col_cat:
    st.markdown('<div class="section-header">🏷️ Sales by Category</div>', unsafe_allow_html=True)
    if "Category" in df.columns:
        top_n_cat = st.slider("Top N categories", 3, 20, 10, key="top_n_cat")
        cat_data = (
            df.groupby("Category")["Sales"]
            .sum()
            .nlargest(top_n_cat)
            .reset_index()
            .sort_values("Sales", ascending=True)
        )
        fig = px.bar(
            cat_data, y="Category", x="Sales", orientation="h",
            color="Sales",
            color_continuous_scale=["#1e1b4b", "#8b5cf6", "#06b6d4"],
            template="plotly_dark",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            margin=dict(l=20, r=20, t=10, b=20),
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

with col_sub:
    st.markdown('<div class="section-header">📦 Sales by Sub-Category</div>', unsafe_allow_html=True)
    if "Sub_Category" in df.columns:
        top_n_sub = st.slider("Top N sub-categories", 5, 20, 10, key="top_n_sub")
        sub_data = (
            df.groupby("Sub_Category")["Sales"]
            .sum()
            .nlargest(top_n_sub)
            .reset_index()
            .sort_values("Sales", ascending=True)
        )
        fig = px.bar(
            sub_data, y="Sub_Category", x="Sales", orientation="h",
            color="Sales",
            color_continuous_scale=["#1a1a2e", "#ec4899", "#f59e0b"],
            template="plotly_dark",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            margin=dict(l=20, r=20, t=10, b=20),
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ─── 3. Profit Analysis ───
st.markdown('<div class="section-header">💰 Profit Analysis</div>', unsafe_allow_html=True)

col_scatter, col_top = st.columns(2)

with col_scatter:
    st.markdown("#### Sales vs Profit")
    color_by = "Category" if "Category" in df.columns else None
    fig = px.scatter(
        df, x="Sales", y="Profit",
        color=color_by,
        color_discrete_sequence=px.colors.qualitative.Bold,
        opacity=0.6,
        template="plotly_dark",
        hover_data=["Product"] if "Product" in df.columns else None,
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=10, b=20),
        height=400,
        legend=dict(orientation="h", y=-0.15),
    )
    # Zero profit line
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(239,68,68,0.4)")
    st.plotly_chart(fig, use_container_width=True)

with col_top:
    st.markdown("#### Top Profitable Products")
    if "Product" in df.columns:
        top_n_prod = st.slider("Top N products", 5, 20, 10, key="top_n_prod")
        prod_profit = (
            df.groupby("Product")["Profit"]
            .sum()
            .nlargest(top_n_prod)
            .reset_index()
            .sort_values("Profit", ascending=True)
        )
        fig = px.bar(
            prod_profit, y="Product", x="Profit", orientation="h",
            color="Profit",
            color_continuous_scale=["#ef4444", "#f59e0b", "#22c55e"],
            template="plotly_dark",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            margin=dict(l=20, r=20, t=10, b=20),
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ─── 4. Regional Performance ───
st.markdown('<div class="section-header">🌍 Regional Performance</div>', unsafe_allow_html=True)

if "Region" in df.columns:
    col_reg1, col_reg2 = st.columns(2)

    with col_reg1:
        reg_agg = df.groupby("Region").agg({"Sales": "sum", "Profit": "sum"}).reset_index()
        fig = px.bar(
            reg_agg, x="Region", y=["Sales", "Profit"],
            barmode="group",
            color_discrete_sequence=["#8b5cf6", "#22c55e"],
            template="plotly_dark",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=10, b=20),
            height=350,
            legend=dict(orientation="h", y=-0.15),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_reg2:
        reg_agg["Profit_Margin"] = np.where(
            reg_agg["Sales"] != 0,
            reg_agg["Profit"] / reg_agg["Sales"] * 100,
            0,
        )
        fig = px.bar(
            reg_agg, x="Region", y="Profit_Margin",
            color="Profit_Margin",
            color_continuous_scale=["#ef4444", "#f59e0b", "#22c55e"],
            template="plotly_dark",
            labels={"Profit_Margin": "Margin (%)"},
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            margin=dict(l=20, r=20, t=10, b=20),
            height=350,
        )
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ─── 5. Correlation Matrix ───
st.markdown('<div class="section-header">🔗 Correlation Matrix</div>', unsafe_allow_html=True)

numeric_df = df.select_dtypes(include="number")
if len(numeric_df.columns) >= 2:
    corr = numeric_df.corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale=["#1e1b4b", "#8b5cf6", "#06b6d4", "#22c55e"],
        template="plotly_dark",
        aspect="auto",
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=20, b=20),
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.caption("Not enough numeric columns for correlation matrix.")

# ─── 6. Distribution Analysis ───
st.markdown('<div class="section-header">📊 Distribution Analysis</div>', unsafe_allow_html=True)

dist_col = st.selectbox(
    "Select column for distribution",
    numeric_df.columns.tolist(),
    key="dist_col",
)

if dist_col:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df[dist_col],
        nbinsx=50,
        marker_color="#8b5cf6",
        opacity=0.75,
        name="Distribution",
    ))
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=20, b=20),
        height=350,
        xaxis_title=dist_col,
        yaxis_title="Count",
    )
    st.plotly_chart(fig, use_container_width=True)
