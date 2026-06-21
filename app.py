"""
Sales Data Clustering Analysis Dashboard
=========================================
Main entry point. Run with:  streamlit run app.py
"""

import streamlit as st
from pathlib import Path

# ─── Page config (must be first Streamlit call) ───
st.set_page_config(
    page_title="Sales Clustering Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Load custom CSS ───
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

# ─── Additional Streamlit-specific styling ───
st.markdown("""
<style>
/* Sidebar branding */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%);
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    background: linear-gradient(135deg, #8b5cf6 0%, #06b6d4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* Make metric cards look glassy */
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 12px;
    padding: 12px 16px;
    backdrop-filter: blur(8px);
}

[data-testid="stMetricValue"] {
    font-weight: 800;
}

/* Plotly chart containers */
.js-plotly-plot {
    border-radius: 12px;
    overflow: hidden;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #8b5cf6 0%, #06b6d4 100%);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
    transition: all 0.3s ease;
}
.stButton > button:hover {
    box-shadow: 0 0 20px rgba(139, 92, 246, 0.3);
    transform: translateY(-1px);
}

/* Download buttons */
.stDownloadButton > button {
    background: linear-gradient(135deg, #22c55e 0%, #14b8a6 100%);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    font-weight: 600;
    border-radius: 8px 8px 0 0;
}

/* Expander */
.streamlit-expanderHeader {
    font-weight: 600;
    font-size: 1rem;
}

/* Selectbox / multiselect */
.stSelectbox, .stMultiSelect {
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# ─── Sidebar ───
with st.sidebar:
    st.markdown("## 📊 Sales Clustering")
    st.markdown("---")
    st.markdown(
        """
        <div style="font-size: 0.85rem; color: #94a3b8; line-height: 1.7;">
        <b>Navigate</b> using the pages in the sidebar.<br><br>
        📊 <b>Dashboard</b> — KPI overview<br>
        📁 <b>Data Explorer</b> — Upload & clean data<br>
        📈 <b>EDA</b> — Interactive charts<br>
        🤖 <b>Clustering</b> — Run ML models<br>
        🎯 <b>Results</b> — Cluster insights<br>
        💡 <b>Recommendations</b> — Business actions<br>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        '<p style="font-size: 0.75rem; color: #64748b;">Built with Streamlit + scikit-learn</p>',
        unsafe_allow_html=True,
    )


# ─── Landing Page ───
st.markdown(
    """
    <div style="text-align: center; padding: 2rem 0 1rem;">
        <h1 style="
            font-size: 2.8rem;
            font-weight: 800;
            background: linear-gradient(135deg, #8b5cf6 0%, #06b6d4 50%, #22c55e 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 0.5rem;
        ">Sales Clustering Dashboard</h1>
        <p style="font-size: 1.15rem; color: #94a3b8; max-width: 700px; margin: 0 auto;">
            Discover hidden customer segments, identify profit drivers, and generate
            actionable business recommendations powered by machine learning.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<br>", unsafe_allow_html=True)

# Quick-start cards
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
        <div class="kpi-card animate-fade-in">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">📁</div>
            <div class="kpi-label">Step 1</div>
            <h3 style="margin: 0.25rem 0; color: #f1f5f9;">Upload Data</h3>
            <p style="font-size: 0.85rem; color: #94a3b8;">
                Upload your sales CSV or Excel file, or use the built-in sample dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="kpi-card animate-fade-in" style="animation-delay: 0.15s;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">🤖</div>
            <div class="kpi-label">Step 2</div>
            <h3 style="margin: 0.25rem 0; color: #f1f5f9;">Run Clustering</h3>
            <p style="font-size: 0.85rem; color: #94a3b8;">
                Choose features, find the optimal K, and run K-Means, DBSCAN, or Hierarchical.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        """
        <div class="kpi-card animate-fade-in" style="animation-delay: 0.3s;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">💡</div>
            <div class="kpi-label">Step 3</div>
            <h3 style="margin: 0.25rem 0; color: #f1f5f9;">Get Insights</h3>
            <p style="font-size: 0.85rem; color: #94a3b8;">
                View cluster profiles, auto-generated insights, and download business reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# Feature highlights
st.markdown('<div class="section-header">✨ Key Features</div>', unsafe_allow_html=True)

features = [
    ("📊", "Interactive EDA", "Sales trends, category analysis, regional performance, and correlation matrices."),
    ("🧹", "Smart Data Cleaning", "Auto-handle missing values, duplicates, outliers, and type coercion."),
    ("🔬", "Multi-Algorithm ML", "Compare K-Means, DBSCAN, and Hierarchical clustering side-by-side."),
    ("🎯", "RFM Analysis", "Segment customers by Recency, Frequency, and Monetary value."),
    ("🧠", "Auto Insights", "AI-generated natural language business insights from your clusters."),
    ("📥", "Export Reports", "Download clustered data as CSV or multi-sheet Excel workbook."),
]

cols = st.columns(3)
for i, (icon, title, desc) in enumerate(features):
    with cols[i % 3]:
        st.markdown(
            f"""
            <div class="insight-card">
                <span class="insight-icon">{icon}</span>
                <strong style="color: #f1f5f9;">{title}</strong>
                <p style="font-size: 0.85rem; color: #94a3b8; margin: 0.25rem 0 0 0;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div style="text-align: center; padding: 2rem 0; color: #64748b; font-size: 0.85rem;">
        👈 Select a page from the sidebar to get started.
    </div>
    """,
    unsafe_allow_html=True,
)
