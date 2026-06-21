"""
📁 Data Explorer — Upload, preview, and clean datasets.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.data_loader import load_data, load_sample_data, get_data_summary
from utils.data_cleaner import clean_data

st.set_page_config(page_title="Data Explorer | Sales Clustering", page_icon="📁", layout="wide")

css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

st.markdown(
    '<h1 style="background: linear-gradient(135deg, #8b5cf6, #06b6d4); '
    '-webkit-background-clip: text; -webkit-text-fill-color: transparent; '
    'font-weight: 800;">📁 Data Explorer</h1>',
    unsafe_allow_html=True,
)

# ─── Upload Section ───
st.markdown('<div class="section-header">📤 Upload Dataset</div>', unsafe_allow_html=True)

col_upload, col_sample = st.columns([3, 1])

with col_upload:
    uploaded_file = st.file_uploader(
        "Upload your sales data (CSV or Excel)",
        type=["csv", "xlsx", "xls"],
        help="The file must contain at least 'Sales' and 'Profit' columns.",
    )

with col_sample:
    st.markdown("<br>", unsafe_allow_html=True)
    use_sample = st.button("📦 Use Sample Data", use_container_width=True)

# ─── Load data ───
if uploaded_file is not None:
    try:
        df = load_data(uploaded_file)
        st.session_state.df = df
        st.success(f"✅ Loaded **{uploaded_file.name}** — {len(df):,} rows × {len(df.columns)} columns")
    except ValueError as e:
        st.error(str(e))
        st.stop()
elif use_sample:
    try:
        df = load_sample_data()
        st.session_state.df = df
        st.success("✅ Loaded sample dataset — 1,000 rows × 16 columns")
    except FileNotFoundError:
        st.error("Sample dataset not found. Run `python generate_sample_data.py` first.")
        st.stop()
elif "df" in st.session_state and st.session_state.df is not None:
    df = st.session_state.df
else:
    st.info("👆 Upload a file or click **Use Sample Data** to get started.")
    st.stop()

# ─── Data Overview ───
st.markdown('<div class="section-header">📋 Data Overview</div>', unsafe_allow_html=True)

summary = get_data_summary(df)

m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    st.metric("Records", f"{summary['records']:,}")
with m2:
    st.metric("Customers", f"{summary['customers']:,}" if isinstance(summary['customers'], int) else "N/A")
with m3:
    st.metric("Total Sales", f"${summary['total_sales']:,.0f}")
with m4:
    st.metric("Total Profit", f"${summary['total_profit']:,.0f}")
with m5:
    st.metric("Missing Values", f"{summary['missing_values']:,}")

# ─── Preview ───
st.markdown('<div class="section-header">👁️ Data Preview</div>', unsafe_allow_html=True)

tab_preview, tab_info, tab_missing = st.tabs(["📄 Preview", "ℹ️ Column Info", "🔍 Missing Values"])

with tab_preview:
    n_rows = st.slider("Rows to display", 5, 100, 20, key="preview_rows")
    st.dataframe(df.head(n_rows), use_container_width=True, height=400)

with tab_info:
    col_info = pd.DataFrame({
        "Column": df.columns,
        "Type": df.dtypes.astype(str).values,
        "Non-Null": df.notnull().sum().values,
        "Null": df.isnull().sum().values,
        "Unique": df.nunique().values,
    })
    st.dataframe(col_info, use_container_width=True, height=400)

with tab_missing:
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) == 0:
        st.success("🎉 No missing values found!")
    else:
        fig = px.bar(
            x=missing.index,
            y=missing.values,
            labels={"x": "Column", "y": "Missing Count"},
            color=missing.values,
            color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"],
            template="plotly_dark",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            margin=dict(l=20, r=20, t=20, b=20),
            height=350,
        )
        st.plotly_chart(fig, use_container_width=True)

# ─── Data Cleaning ───
st.markdown('<div class="section-header">🧹 Data Cleaning</div>', unsafe_allow_html=True)

with st.expander("⚙️ Cleaning Options", expanded=True):
    c1, c2, c3 = st.columns(3)

    with c1:
        remove_dupes = st.checkbox("Remove duplicate rows", value=True)
        fix_neg_qty = st.checkbox("Fix negative quantities", value=True)

    with c2:
        missing_strategy = st.selectbox(
            "Handle missing values",
            ["drop", "fill_mean", "fill_median", "fill_zero"],
            format_func=lambda x: {
                "drop": "Drop rows with missing values",
                "fill_mean": "Fill with mean",
                "fill_median": "Fill with median",
                "fill_zero": "Fill with zero",
            }[x],
        )

    with c3:
        remove_outliers = st.checkbox("Remove outliers", value=False)
        if remove_outliers:
            outlier_method = st.selectbox("Outlier method", ["iqr", "zscore"])
            numeric_cols = df.select_dtypes(include="number").columns.tolist()
            outlier_cols = st.multiselect("Columns for outlier detection", numeric_cols, default=["Sales", "Profit"])
        else:
            outlier_method = "iqr"
            outlier_cols = []

    if st.button("🚀 Clean Data", type="primary", use_container_width=True):
        cleaned_df, report = clean_data(
            df,
            remove_duplicates=remove_dupes,
            handle_missing=missing_strategy,
            fix_negative_qty=fix_neg_qty,
            remove_outliers=remove_outliers,
            outlier_method=outlier_method,
            outlier_cols=outlier_cols,
        )
        st.session_state.df = cleaned_df

        # Report
        st.markdown('<div class="section-header">📋 Cleaning Report</div>', unsafe_allow_html=True)
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.metric("Duplicates Removed", report["duplicates_removed"])
        with r2:
            st.metric("Missing Handled", report["missing_handled"])
        with r3:
            st.metric("Neg Qty Fixed", report["negative_qty_fixed"])
        with r4:
            st.metric("Outliers Removed", report["outliers_removed"])

        st.metric("Final Dataset Size", f"{report['final_rows']:,} rows (from {report['original_rows']:,})")

        if report["type_coercions"]:
            st.info(f"🔄 Auto-converted columns: {', '.join(report['type_coercions'])}")

        st.success("✅ Dataset cleaned and updated!")
        st.dataframe(cleaned_df.head(10), use_container_width=True)

# ─── Download cleaned data ───
if "df" in st.session_state:
    st.markdown("<br>", unsafe_allow_html=True)
    csv = st.session_state.df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download Cleaned Data (CSV)",
        data=csv,
        file_name="cleaned_sales_data.csv",
        mime="text/csv",
        use_container_width=True,
    )
