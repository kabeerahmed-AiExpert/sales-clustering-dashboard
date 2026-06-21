"""
💡 Recommendations — Business actions, RFM analysis, algorithm comparison, and report downloads.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.feature_engine import compute_rfm
from utils.ml_engine import run_kmeans, run_dbscan, run_hierarchical, scale_features
from utils.report_exporter import export_csv, export_excel, export_insights_text
from utils.cluster_profiler import profile_clusters

st.set_page_config(page_title="Recommendations | Sales Clustering", page_icon="💡", layout="wide")

css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

st.markdown(
    '<h1 style="background: linear-gradient(135deg, #8b5cf6, #06b6d4); '
    '-webkit-background-clip: text; -webkit-text-fill-color: transparent; '
    'font-weight: 800;">💡 Recommendations & Reports</h1>',
    unsafe_allow_html=True,
)

# ─── Business Recommendations ───
st.markdown('<div class="section-header">🎯 Business Recommendations</div>', unsafe_allow_html=True)

if "cluster_labels" in st.session_state and st.session_state.cluster_labels:
    labels = st.session_state.cluster_labels

    for cid, info in sorted(labels.items()):
        rec_icon = {
            "🏆 VIP Customers": "👑",
            "🔖 Discount Seekers": "💸",
            "🌱 Growth Potential": "🚀",
            "⚠️ At-Risk Customers": "🔔",
            "📊 Average Performers": "📈",
        }.get(info["label"], "📋")

        st.markdown(
            f"""
            <div class="rec-card priority-{info['priority']}">
                <div class="rec-title">{rec_icon} {info['label']} (Cluster {cid})</div>
                <div class="rec-description">
                    <strong>Business Meaning:</strong> {info['meaning']}<br>
                    <strong>Action:</strong> {info['recommendation']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    st.info("Run clustering on the **🤖 Clustering** page first to see recommendations.")

st.markdown("---")

# ─── RFM Analysis ───
st.markdown('<div class="section-header">🔄 RFM Analysis</div>', unsafe_allow_html=True)

if "df" in st.session_state and st.session_state.df is not None:
    df = st.session_state.df

    if all(c in df.columns for c in ("Customer_ID", "Order_Date", "Sales")):
        try:
            rfm = compute_rfm(df)
            st.session_state.rfm = rfm

            # RFM Summary
            r1, r2, r3 = st.columns(3)
            with r1:
                st.metric("Champions", int((rfm["RFM_Segment"] == "Champions").sum()))
            with r2:
                st.metric("Loyal Customers", int((rfm["RFM_Segment"] == "Loyal Customers").sum()))
            with r3:
                st.metric("At Risk / Hibernating",
                          int(rfm["RFM_Segment"].isin(["At Risk", "Hibernating"]).sum()))

            # RFM Segment Distribution
            col_rfm1, col_rfm2 = st.columns(2)

            with col_rfm1:
                seg_counts = rfm["RFM_Segment"].value_counts().reset_index()
                seg_counts.columns = ["Segment", "Count"]
                segment_colors = {
                    "Champions": "#8b5cf6",
                    "Loyal Customers": "#22c55e",
                    "Potential Loyalists": "#3b82f6",
                    "At Risk": "#f59e0b",
                    "Hibernating": "#ef4444",
                }
                fig = px.bar(
                    seg_counts, x="Segment", y="Count",
                    color="Segment",
                    color_discrete_map=segment_colors,
                    template="plotly_dark",
                )
                fig.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                    margin=dict(l=20, r=20, t=10, b=20),
                    height=350,
                )
                st.plotly_chart(fig, use_container_width=True)

            with col_rfm2:
                fig = px.scatter(
                    rfm, x="Frequency", y="Monetary",
                    color="RFM_Segment",
                    size="Recency",
                    color_discrete_map=segment_colors,
                    template="plotly_dark",
                    opacity=0.7,
                    hover_data=["Customer_ID"],
                )
                fig.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=20, r=20, t=10, b=20),
                    height=350,
                    legend=dict(orientation="h", y=-0.2),
                )
                st.plotly_chart(fig, use_container_width=True)

            with st.expander("📋 RFM Data Table"):
                st.dataframe(rfm, use_container_width=True, height=300)

        except Exception as e:
            st.warning(f"RFM analysis failed: {e}")
    else:
        st.info("RFM requires `Customer_ID`, `Order_Date`, and `Sales` columns.")
else:
    st.info("Load a dataset first.")

st.markdown("---")

# ─── Algorithm Comparison ───
st.markdown('<div class="section-header">⚖️ Algorithm Comparison</div>', unsafe_allow_html=True)

if "cluster_result" in st.session_state and "X_scaled" in st.session_state:
    cust_df = st.session_state.cluster_result
    X_scaled = st.session_state.X_scaled
    features = st.session_state.get("cluster_features", [])

    if st.button("🔬 Compare All Algorithms", type="primary", use_container_width=True):
        with st.spinner("Running K-Means, DBSCAN, and Hierarchical..."):
            k = cust_df["Cluster"].nunique()
            if k < 2:
                k = 3

            km_result = run_kmeans(X_scaled, k)
            db_result = run_dbscan(X_scaled, eps=0.5, min_samples=5)
            hc_result = run_hierarchical(X_scaled, k)

            comparison = pd.DataFrame([
                {
                    "Algorithm": "K-Means",
                    "Clusters Found": k,
                    "Silhouette Score": f"{km_result['silhouette']:.3f}",
                    "Noise Points": 0,
                    "Best For": "Well-separated, spherical clusters",
                },
                {
                    "Algorithm": "DBSCAN",
                    "Clusters Found": db_result["n_clusters"],
                    "Silhouette Score": f"{db_result['silhouette']:.3f}",
                    "Noise Points": db_result["n_noise"],
                    "Best For": "Irregular shapes, outlier detection",
                },
                {
                    "Algorithm": "Hierarchical",
                    "Clusters Found": k,
                    "Silhouette Score": f"{hc_result['silhouette']:.3f}",
                    "Noise Points": 0,
                    "Best For": "Hierarchical relationships, dendrograms",
                },
            ])

            st.dataframe(comparison, use_container_width=True, hide_index=True)

            # Visual comparison
            scores = [km_result["silhouette"], db_result["silhouette"], hc_result["silhouette"]]
            algos = ["K-Means", "DBSCAN", "Hierarchical"]
            best_idx = int(np.argmax(scores))
            bar_colors = ["#8b5cf6" if i != best_idx else "#22c55e" for i in range(3)]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=algos, y=scores,
                marker_color=bar_colors,
                text=[f"{s:.3f}" for s in scores],
                textposition="outside",
            ))
            fig.update_layout(
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                yaxis_title="Silhouette Score",
                height=350,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(
                f"""
                <div class="insight-card">
                    <span class="insight-icon">🏆</span>
                    <span class="insight-text">
                        Best performing algorithm: <strong>{algos[best_idx]}</strong>
                        with a silhouette score of <strong>{scores[best_idx]:.3f}</strong>
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
else:
    st.info("Run clustering first on the **🤖 Clustering** page.")

st.markdown("---")

# ─── Download Reports ───
st.markdown('<div class="section-header">📥 Download Reports</div>', unsafe_allow_html=True)

if "cluster_result" in st.session_state:
    cust_df = st.session_state.cluster_result
    features = st.session_state.get("cluster_features", [])
    insights = st.session_state.get("cluster_insights", [])
    labels_data = st.session_state.get("cluster_labels", {})

    col_d1, col_d2, col_d3 = st.columns(3)

    with col_d1:
        st.markdown(
            """
            <div class="glass-panel" style="text-align: center;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">📄</div>
                <h4 style="color: #f1f5f9;">Clustered Dataset</h4>
                <p style="color: #94a3b8; font-size: 0.85rem;">CSV with cluster labels</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            "📥 Download CSV",
            data=export_csv(cust_df),
            file_name="clustered_customers.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_d2:
        st.markdown(
            """
            <div class="glass-panel" style="text-align: center;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">📊</div>
                <h4 style="color: #f1f5f9;">Excel Workbook</h4>
                <p style="color: #94a3b8; font-size: 0.85rem;">Data + Profiles + Insights</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        profile_features = [f for f in features if f in cust_df.columns]
        profiles_df = None
        if profile_features:
            profiles_df = profile_clusters(cust_df, "Cluster", profile_features)

        st.download_button(
            "📥 Download Excel",
            data=export_excel(cust_df, profiles_df, insights),
            file_name="sales_clustering_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    with col_d3:
        st.markdown(
            """
            <div class="glass-panel" style="text-align: center;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">📝</div>
                <h4 style="color: #f1f5f9;">Text Report</h4>
                <p style="color: #94a3b8; font-size: 0.85rem;">Business insights summary</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        report_text = export_insights_text(insights, labels_data)
        st.download_button(
            "📥 Download Report",
            data=report_text.encode("utf-8"),
            file_name="business_insights_report.txt",
            mime="text/plain",
            use_container_width=True,
        )

    # RFM download
    if "rfm" in st.session_state:
        st.markdown("<br>", unsafe_allow_html=True)
        st.download_button(
            "📥 Download RFM Analysis (CSV)",
            data=export_csv(st.session_state.rfm),
            file_name="rfm_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )
else:
    st.info("Complete the clustering pipeline first to generate downloadable reports.")
