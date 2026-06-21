"""
🤖 Clustering — Feature selection, optimal K analysis, and multi-algorithm clustering.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.feature_engine import compute_customer_features
from utils.ml_engine import (
    scale_features, find_optimal_k,
    run_kmeans, run_dbscan, run_hierarchical,
    reduce_pca,
)

st.set_page_config(page_title="Clustering | Sales Clustering", page_icon="🤖", layout="wide")

css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

st.markdown(
    '<h1 style="background: linear-gradient(135deg, #8b5cf6, #06b6d4); '
    '-webkit-background-clip: text; -webkit-text-fill-color: transparent; '
    'font-weight: 800;">🤖 Clustering Analysis</h1>',
    unsafe_allow_html=True,
)

# Check data
if "df" not in st.session_state or st.session_state.df is None:
    st.warning("⚠️ No dataset loaded. Go to **📁 Data Explorer** to upload one.")
    st.stop()

df = st.session_state.df

# ─── Step 1: Feature Engineering ───
st.markdown('<div class="section-header">⚙️ Step 1: Prepare Customer Features</div>', unsafe_allow_html=True)

with st.expander("ℹ️ How it works", expanded=False):
    st.markdown(
        """
        The raw transaction data is **aggregated per customer** to create features like:
        - **Total Sales** — lifetime spend
        - **Total Profit** — lifetime profit contribution
        - **Avg Order Value** — average per-order spend
        - **Order Count / Frequency** — how often they buy
        - **Avg Discount** — discount sensitivity
        - **Recency (days)** — days since last purchase
        - **Profit Margin (%)** — profitability ratio
        """
    )

if "Customer_ID" not in df.columns:
    st.error("❌ `Customer_ID` column is required for customer-level clustering. Please check your data.")
    st.stop()

# Compute customer features
try:
    cust_df = compute_customer_features(df)
    st.success(f"✅ Computed features for **{len(cust_df):,}** customers.")
except Exception as e:
    st.error(f"Feature engineering failed: {e}")
    st.stop()

# Preview
with st.expander("👁️ Preview Customer Features", expanded=False):
    st.dataframe(cust_df.head(20), use_container_width=True)

st.markdown("---")

# ─── Step 2: Feature Selection ───
st.markdown('<div class="section-header">🎯 Step 2: Select Features for Clustering</div>', unsafe_allow_html=True)

numeric_cols = cust_df.select_dtypes(include="number").columns.tolist()
# Remove ID-like columns
exclude = {"Customer_ID"}
feature_options = [c for c in numeric_cols if c not in exclude]

default_features = [f for f in ["Total_Sales", "Total_Profit", "Frequency", "Avg_Order_Value", "Profit_Margin"]
                    if f in feature_options]

selected_features = st.multiselect(
    "Choose features to cluster on",
    feature_options,
    default=default_features,
    help="Select 2+ numerical features. Features will be standardized before clustering.",
)

if len(selected_features) < 2:
    st.warning("⚠️ Please select at least **2 features** to continue.")
    st.stop()

# ─── Outlier removal option ───
col_out1, col_out2 = st.columns([1, 3])
with col_out1:
    remove_out = st.checkbox("Remove outliers (IQR)", value=True)
with col_out2:
    pass

if remove_out:
    from utils.data_cleaner import _remove_outliers_iqr
    before_count = len(cust_df)
    cust_df = _remove_outliers_iqr(cust_df, selected_features)
    removed = before_count - len(cust_df)
    if removed > 0:
        st.info(f"🔧 Removed **{removed}** outlier customers (IQR method). Remaining: **{len(cust_df):,}**")

# Scale
X_scaled, scaler = scale_features(cust_df, selected_features)
st.markdown(f"✅ Scaled **{len(selected_features)}** features using StandardScaler.")

st.markdown("---")

# ─── Step 3: Optimal K Selection ───
st.markdown('<div class="section-header">📉 Step 3: Find Optimal Number of Clusters</div>', unsafe_allow_html=True)

k_min, k_max = st.slider("K range", 2, 15, (2, 10), key="k_range")

if st.button("🔍 Analyze Optimal K", type="primary", use_container_width=True):
    with st.spinner("Computing elbow and silhouette scores..."):
        results = find_optimal_k(X_scaled, k_range=range(k_min, k_max + 1))
        st.session_state.optimal_k_results = results

if "optimal_k_results" in st.session_state:
    results = st.session_state.optimal_k_results

    col_elbow, col_sil = st.columns(2)

    with col_elbow:
        st.markdown("#### 📐 Elbow Method")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=results["k_values"],
            y=results["inertias"],
            mode="lines+markers",
            line=dict(color="#8b5cf6", width=2.5),
            marker=dict(size=8, color="#06b6d4"),
            name="Inertia",
        ))
        fig.update_layout(
            template="plotly_dark",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Number of Clusters (K)",
            yaxis_title="Inertia",
            height=380,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_sil:
        st.markdown("#### 🎯 Silhouette Score")
        colors = ["#22c55e" if k == results["best_k_silhouette"] else "#8b5cf6"
                  for k in results["k_values"]]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=results["k_values"],
            y=results["silhouette_scores"],
            marker_color=colors,
            name="Silhouette",
        ))
        fig.update_layout(
            template="plotly_dark",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Number of Clusters (K)",
            yaxis_title="Silhouette Score",
            height=380,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        f"""
        <div class="insight-card">
            <span class="insight-icon">🏆</span>
            <span class="insight-text">
                Best K by Silhouette Score: <strong>K = {results['best_k_silhouette']}</strong>
                (score: {results['silhouette_scores'][results['k_values'].index(results['best_k_silhouette'])]:.3f})
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# ─── Step 4: Run Clustering ───
st.markdown('<div class="section-header">🚀 Step 4: Run Clustering</div>', unsafe_allow_html=True)

col_algo, col_params = st.columns([1, 2])

with col_algo:
    algorithm = st.selectbox(
        "Algorithm",
        ["K-Means", "DBSCAN", "Hierarchical"],
        help="K-Means is recommended for most use cases.",
    )

with col_params:
    if algorithm == "K-Means":
        best_k_default = st.session_state.get("optimal_k_results", {}).get("best_k_silhouette", 3)
        n_clusters = st.number_input("Number of clusters (K)", 2, 15, int(best_k_default))
    elif algorithm == "DBSCAN":
        eps = st.slider("Epsilon (distance)", 0.1, 3.0, 0.5, 0.1)
        min_samples = st.number_input("Min samples", 2, 20, 5)
    else:  # Hierarchical
        n_clusters = st.number_input("Number of clusters", 2, 15, 3)

if st.button("🤖 Run Clustering", type="primary", use_container_width=True):
    with st.spinner(f"Running {algorithm}..."):
        if algorithm == "K-Means":
            result = run_kmeans(X_scaled, n_clusters)
        elif algorithm == "DBSCAN":
            result = run_dbscan(X_scaled, eps, min_samples)
        else:
            result = run_hierarchical(X_scaled, n_clusters)

        cust_df = cust_df.copy()
        cust_df["Cluster"] = result["labels"]

        st.session_state.cluster_result = cust_df
        st.session_state.cluster_features = selected_features
        st.session_state.cluster_algo_result = result
        st.session_state.X_scaled = X_scaled

    st.success(f"✅ {algorithm} complete! Silhouette Score: **{result['silhouette']:.3f}**")

    if algorithm == "DBSCAN":
        st.info(f"Clusters found: **{result['n_clusters']}** | Noise points: **{result['n_noise']}**")

    # ─── Visualizations ───
    st.markdown('<div class="section-header">📊 Cluster Visualization</div>', unsafe_allow_html=True)

    # PCA 2D
    X_pca_2d, evr_2d = reduce_pca(X_scaled, 2)
    cust_df["PCA1"] = X_pca_2d[:, 0]
    cust_df["PCA2"] = X_pca_2d[:, 1]

    col_2d, col_dist = st.columns(2)

    with col_2d:
        st.markdown(f"#### 2D PCA Projection (explains {evr_2d:.1%} variance)")
        fig = px.scatter(
            cust_df, x="PCA1", y="PCA2",
            color=cust_df["Cluster"].astype(str),
            color_discrete_sequence=px.colors.qualitative.Bold,
            template="plotly_dark",
            opacity=0.7,
            hover_data=["Customer_ID"] if "Customer_ID" in cust_df.columns else None,
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=10, b=20),
            height=450,
            legend_title="Cluster",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_dist:
        st.markdown("#### Cluster Size Distribution")
        dist = cust_df["Cluster"].value_counts().reset_index()
        dist.columns = ["Cluster", "Count"]
        dist["Cluster"] = dist["Cluster"].astype(str)
        fig = px.pie(
            dist, names="Cluster", values="Count",
            color_discrete_sequence=px.colors.qualitative.Bold,
            template="plotly_dark",
            hole=0.4,
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=10, b=20),
            height=450,
        )
        st.plotly_chart(fig, use_container_width=True)

    # 3D PCA
    if len(selected_features) >= 3:
        with st.expander("🌐 3D PCA Visualization", expanded=False):
            X_pca_3d, evr_3d = reduce_pca(X_scaled, 3)
            cust_df["PCA3"] = X_pca_3d[:, 2]
            fig = px.scatter_3d(
                cust_df, x="PCA1", y="PCA2", z="PCA3",
                color=cust_df["Cluster"].astype(str),
                color_discrete_sequence=px.colors.qualitative.Bold,
                template="plotly_dark",
                opacity=0.7,
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                height=550,
                margin=dict(l=0, r=0, t=0, b=0),
            )
            st.plotly_chart(fig, use_container_width=True)

    # Store updated cust_df
    st.session_state.cluster_result = cust_df

    st.markdown(
        """
        <div class="insight-card">
            <span class="insight-icon">➡️</span>
            <span class="insight-text">
                Head to <strong>🎯 Results</strong> for cluster profiling and business insights.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
