"""
🎯 Results — Cluster profiling, business labels, and auto-generated insights.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.cluster_profiler import profile_clusters, label_clusters, get_cluster_comparison
from utils.insight_generator import generate_insights

st.set_page_config(page_title="Results | Sales Clustering", page_icon="🎯", layout="wide")

css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

st.markdown(
    '<h1 style="background: linear-gradient(135deg, #8b5cf6, #06b6d4); '
    '-webkit-background-clip: text; -webkit-text-fill-color: transparent; '
    'font-weight: 800;">🎯 Cluster Results</h1>',
    unsafe_allow_html=True,
)

# Check clustering results
if "cluster_result" not in st.session_state or st.session_state.cluster_result is None:
    st.warning("⚠️ No clustering results found. Run the model on **🤖 Clustering** first.")
    st.stop()

cust_df = st.session_state.cluster_result
features = st.session_state.get("cluster_features", [])
algo_result = st.session_state.get("cluster_algo_result", {})

# ─── Algorithm Summary ───
st.markdown('<div class="section-header">📊 Clustering Summary</div>', unsafe_allow_html=True)

s1, s2, s3, s4 = st.columns(4)
with s1:
    st.metric("Algorithm", algo_result.get("algorithm", "K-Means"))
with s2:
    st.metric("Clusters", cust_df["Cluster"].nunique())
with s3:
    st.metric("Silhouette Score", f"{algo_result.get('silhouette', 0):.3f}")
with s4:
    st.metric("Customers", f"{len(cust_df):,}")

st.markdown("---")

# ─── Cluster Profiles ───
st.markdown('<div class="section-header">📋 Cluster Profiles</div>', unsafe_allow_html=True)

profile_features = [f for f in features if f in cust_df.columns]
if profile_features:
    profiles = profile_clusters(cust_df, "Cluster", profile_features)
    st.dataframe(profiles.style.format("{:.2f}"), use_container_width=True)

st.markdown("---")

# ─── Business Labels ───
st.markdown('<div class="section-header">🏷️ Business Segment Labels</div>', unsafe_allow_html=True)

sales_col = "Total_Sales" if "Total_Sales" in cust_df.columns else features[0]
profit_col = "Total_Profit" if "Total_Profit" in cust_df.columns else (features[1] if len(features) > 1 else features[0])

try:
    labels = label_clusters(cust_df, "Cluster", sales_col, profit_col)
    st.session_state.cluster_labels = labels

    for cid, info in sorted(labels.items()):
        badge_class = {
            "high": "vip" if "VIP" in info["label"] else "risk",
            "medium": "growth" if "Growth" in info["label"] else "discount",
            "low": "growth",
        }.get(info["priority"], "growth")

        st.markdown(
            f"""
            <div class="rec-card priority-{info['priority']}" style="margin-bottom: 1rem;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <span class="cluster-badge {badge_class}">Cluster {cid}</span>
                        <span style="font-size: 1.15rem; font-weight: 700; color: #f1f5f9; margin-left: 0.75rem;">
                            {info['label']}
                        </span>
                    </div>
                    <span class="status-pill {'danger' if info['priority'] == 'high' else ('warning' if info['priority'] == 'medium' else 'success')}">
                        {info['priority'].upper()} PRIORITY
                    </span>
                </div>
                <p style="color: #94a3b8; margin: 0.5rem 0 0.25rem; font-size: 0.9rem;">
                    <strong>Meaning:</strong> {info['meaning']}
                </p>
                <p style="color: #94a3b8; font-size: 0.85rem; margin: 0;">
                    Avg Sales: <strong>${info['avg_sales']:,.2f}</strong> &nbsp;|&nbsp;
                    Avg Profit: <strong>${info['avg_profit']:,.2f}</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
except Exception as e:
    st.warning(f"Could not auto-label clusters: {e}")
    labels = {}

st.markdown("---")

# ─── Radar Chart ───
st.markdown('<div class="section-header">🕸️ Cluster Comparison (Radar)</div>', unsafe_allow_html=True)

if profile_features:
    comparison = get_cluster_comparison(cust_df, "Cluster", profile_features)

    # Normalise for radar
    comp_norm = (comparison - comparison.min()) / (comparison.max() - comparison.min() + 1e-10)

    colors = px.colors.qualitative.Bold
    fig = go.Figure()

    for i, (cluster_id, row) in enumerate(comp_norm.iterrows()):
        label_name = labels.get(cluster_id, {}).get("label", f"Cluster {cluster_id}")
        fig.add_trace(go.Scatterpolar(
            r=row.values.tolist() + [row.values[0]],  # close the shape
            theta=profile_features + [profile_features[0]],
            fill="toself",
            fillcolor=f"rgba({int(colors[i % len(colors)][1:3], 16)}, "
                      f"{int(colors[i % len(colors)][3:5], 16)}, "
                      f"{int(colors[i % len(colors)][5:7], 16)}, 0.15)",
            line=dict(color=colors[i % len(colors)], width=2),
            name=label_name,
        ))

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                showline=False,
                showticklabels=False,
                range=[0, 1],
                gridcolor="rgba(255,255,255,0.08)",
            ),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
        ),
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=500,
        margin=dict(l=60, r=60, t=40, b=40),
        legend=dict(orientation="h", y=-0.1),
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ─── Auto Insights ───
st.markdown('<div class="section-header">🧠 Auto-Generated Insights</div>', unsafe_allow_html=True)

try:
    freq_col = "Frequency" if "Frequency" in cust_df.columns else None
    insights = generate_insights(cust_df, "Cluster", sales_col, profit_col, freq_col)
    st.session_state.cluster_insights = insights

    for ins in insights:
        st.markdown(
            f"""
            <div class="insight-card">
                <span class="insight-icon">{ins['icon']}</span>
                <span class="insight-text">{ins['text']}</span>
                <span class="status-pill success" style="margin-left: 0.5rem;">{ins['category']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
except Exception as e:
    st.warning(f"Insight generation failed: {e}")

st.markdown(
    """
    <div class="insight-card" style="border-color: rgba(34, 197, 94, 0.3); margin-top: 1rem;">
        <span class="insight-icon">➡️</span>
        <span class="insight-text">
            Head to <strong>💡 Recommendations</strong> for actionable business strategies and report downloads.
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
