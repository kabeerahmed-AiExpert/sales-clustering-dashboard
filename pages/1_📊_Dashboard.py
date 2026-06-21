"""
📊 Dashboard — KPI overview and quick stats.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.data_loader import load_sample_data, get_data_summary

st.set_page_config(page_title="Dashboard | Sales Clustering", page_icon="📊", layout="wide")

# Load CSS
css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

st.markdown(
    '<h1 style="background: linear-gradient(135deg, #8b5cf6, #06b6d4); '
    '-webkit-background-clip: text; -webkit-text-fill-color: transparent; '
    'font-weight: 800;">📊 Dashboard</h1>',
    unsafe_allow_html=True,
)

# ─── Load data ───
if "df" in st.session_state and st.session_state.df is not None:
    df = st.session_state.df
    st.info("Using uploaded dataset.")
else:
    try:
        df = load_sample_data()
        st.session_state.df = df
    except FileNotFoundError:
        st.warning("No dataset loaded. Go to **📁 Data Explorer** to upload one or generate the sample data.")
        st.stop()

summary = get_data_summary(df)

# ─── KPI Row ───
st.markdown('<div class="section-header">📈 Key Metrics</div>', unsafe_allow_html=True)

k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Total Records</div>
            <div class="kpi-value">{summary['records']:,}</div>
        </div>""",
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Customers</div>
            <div class="kpi-value">{summary['customers']:,}</div>
        </div>""",
        unsafe_allow_html=True,
    )

with k3:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Total Sales</div>
            <div class="kpi-value">${summary['total_sales']:,.0f}</div>
        </div>""",
        unsafe_allow_html=True,
    )

with k4:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Total Profit</div>
            <div class="kpi-value">${summary['total_profit']:,.0f}</div>
        </div>""",
        unsafe_allow_html=True,
    )

with k5:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Profit Margin</div>
            <div class="kpi-value">{summary['profit_margin']:.1f}%</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ─── Charts Row ───
col_left, col_right = st.columns(2)

with col_left:
    st.markdown('<div class="section-header">📆 Monthly Sales Trend</div>', unsafe_allow_html=True)
    if "Order_Date" in df.columns:
        monthly = df.set_index("Order_Date").resample("ME")["Sales"].sum().reset_index()
        monthly.columns = ["Month", "Sales"]
        fig = px.area(
            monthly, x="Month", y="Sales",
            color_discrete_sequence=["#8b5cf6"],
            template="plotly_dark",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=20, b=20),
            height=320,
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
        )
        fig.update_traces(
            fill="tozeroy",
            fillcolor="rgba(139, 92, 246, 0.15)",
            line=dict(width=2.5),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("Order_Date column not found.")

with col_right:
    st.markdown('<div class="section-header">🏷️ Sales by Category</div>', unsafe_allow_html=True)
    if "Category" in df.columns:
        cat_sales = df.groupby("Category")["Sales"].sum().reset_index().sort_values("Sales", ascending=True)
        fig = px.bar(
            cat_sales, y="Category", x="Sales", orientation="h",
            color="Sales",
            color_continuous_scale=["#1e1b4b", "#8b5cf6", "#06b6d4"],
            template="plotly_dark",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=20, b=20),
            height=320,
            showlegend=False,
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("Category column not found.")

# ─── Bottom Row ───
col_a, col_b = st.columns(2)

with col_a:
    st.markdown('<div class="section-header">🌍 Regional Performance</div>', unsafe_allow_html=True)
    if "Region" in df.columns:
        reg = df.groupby("Region").agg({"Sales": "sum", "Profit": "sum"}).reset_index()
        fig = px.bar(
            reg, x="Region", y=["Sales", "Profit"],
            barmode="group",
            color_discrete_sequence=["#8b5cf6", "#22c55e"],
            template="plotly_dark",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=20, b=20),
            height=300,
            legend=dict(orientation="h", y=-0.15),
        )
        st.plotly_chart(fig, use_container_width=True)

with col_b:
    st.markdown('<div class="section-header">📊 Cluster Distribution</div>', unsafe_allow_html=True)
    if "cluster_result" in st.session_state and st.session_state.cluster_result is not None:
        cdf = st.session_state.cluster_result
        if "Cluster" in cdf.columns:
            dist = cdf["Cluster"].value_counts().reset_index()
            dist.columns = ["Cluster", "Count"]
            fig = px.pie(
                dist, names="Cluster", values="Count",
                color_discrete_sequence=px.colors.qualitative.Bold,
                template="plotly_dark",
                hole=0.4,
            )
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=20, r=20, t=20, b=20),
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Run clustering first on the 🤖 Clustering page.")
    else:
        st.markdown(
            """
            <div class="glass-panel" style="text-align: center; padding: 3rem;">
                <p style="color: #64748b; font-size: 1.1rem;">🤖 No clusters yet</p>
                <p style="color: #94a3b8; font-size: 0.85rem;">
                    Run the clustering model on the <b>🤖 Clustering</b> page to see distribution here.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ─── Data Quality ───
st.markdown('<div class="section-header">🔍 Data Quality</div>', unsafe_allow_html=True)
q1, q2, q3 = st.columns(3)

missing_pct = (1 - summary["missing_values"] / (summary["records"] * len(df.columns))) * 100

with q1:
    status_class = "success" if summary["missing_values"] == 0 else ("warning" if missing_pct > 95 else "danger")
    st.markdown(
        f"""<div class="glass-panel">
            <span class="status-pill {status_class}">{'Clean' if summary['missing_values'] == 0 else 'Has Issues'}</span>
            <h4 style="color: #f1f5f9; margin: 0.5rem 0 0.25rem;">Missing Values</h4>
            <p style="color: #94a3b8; font-size: 2rem; font-weight: 700;">{summary['missing_values']}</p>
        </div>""",
        unsafe_allow_html=True,
    )

with q2:
    dup_class = "success" if summary["duplicate_rows"] == 0 else "warning"
    st.markdown(
        f"""<div class="glass-panel">
            <span class="status-pill {dup_class}">{'Clean' if summary['duplicate_rows'] == 0 else 'Has Dupes'}</span>
            <h4 style="color: #f1f5f9; margin: 0.5rem 0 0.25rem;">Duplicate Rows</h4>
            <p style="color: #94a3b8; font-size: 2rem; font-weight: 700;">{summary['duplicate_rows']}</p>
        </div>""",
        unsafe_allow_html=True,
    )

with q3:
    st.markdown(
        f"""<div class="glass-panel">
            <span class="status-pill success">Info</span>
            <h4 style="color: #f1f5f9; margin: 0.5rem 0 0.25rem;">Columns</h4>
            <p style="color: #94a3b8; font-size: 2rem; font-weight: 700;">{len(df.columns)}</p>
        </div>""",
        unsafe_allow_html=True,
    )
