<h1 align="center">
  📊 Sales Data Clustering Analysis Dashboard
</h1>

<p align="center">
  <strong>An interactive Streamlit application for customer segmentation using machine learning.</strong><br>
  Discover hidden customer segments, identify profit drivers, and generate actionable business recommendations.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Plotly-5.18+-3F4F75?logo=plotly&logoColor=white" alt="Plotly">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

---

## 🚀 Features

| Feature | Description |
|---------|-------------|
| 📁 **CSV/Excel Upload** | Upload your own sales data with auto-validation and encoding detection |
| 🧹 **Smart Data Cleaning** | Handle missing values, duplicates, outliers (IQR/Z-score), and type coercion |
| 📈 **Interactive EDA** | 6+ chart types: trends, category analysis, profit scatter, correlation matrix |
| 🤖 **Multi-Algorithm Clustering** | K-Means, DBSCAN, and Hierarchical clustering with PCA visualization |
| 📉 **Optimal K Selection** | Elbow Method + Silhouette Score analysis |
| 🎯 **Auto Cluster Profiling** | Business labels: VIP Customers, Discount Seekers, At-Risk, Growth Potential |
| 🧠 **AI-Generated Insights** | Natural language insights like _"Cluster 2 contributes 45% of total revenue"_ |
| 🔄 **RFM Analysis** | Recency, Frequency, Monetary customer segmentation |
| ⚖️ **Algorithm Comparison** | Side-by-side comparison of K-Means vs DBSCAN vs Hierarchical |
| 📥 **Report Export** | Download clustered CSV, multi-sheet Excel workbook, or text report |

## 📸 Screenshots

### Landing Page
> Premium dark theme with glassmorphism design

### Dashboard
> KPI cards, sales trends, regional performance, data quality indicators

### Clustering
> Feature selection, Elbow + Silhouette analysis, 2D/3D PCA scatter plots

### Results
> Radar charts, auto-labeled segments, natural language insights

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Frontend** | Streamlit (multi-page) |
| **Styling** | Custom CSS (glassmorphism dark theme) |
| **Visualization** | Plotly (interactive, 2D/3D) |
| **Machine Learning** | scikit-learn (KMeans, DBSCAN, AgglomerativeClustering, PCA) |
| **Data Processing** | Pandas, NumPy |
| **Export** | CSV, xlsxwriter (multi-sheet Excel) |

---

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/sales-clustering-dashboard.git
cd sales-clustering-dashboard

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 📂 Project Structure

```
sales-clustering-dashboard/
├── app.py                          # Main entry point + landing page
├── requirements.txt                # Python dependencies
├── generate_sample_data.py         # Synthetic dataset generator
├── .gitignore
├── assets/
│   └── style.css                   # Premium dark theme CSS
├── data/
│   └── sample_sales.csv            # 1000-row sample dataset
├── utils/
│   ├── data_loader.py              # CSV/Excel ingestion + validation
│   ├── data_cleaner.py             # Cleaning pipeline
│   ├── feature_engine.py           # Customer aggregation + RFM
│   ├── ml_engine.py                # Scaling, clustering, PCA
│   ├── cluster_profiler.py         # Auto-labeling + recommendations
│   ├── insight_generator.py        # NL insight generation
│   └── report_exporter.py          # CSV, Excel, text export
└── pages/
    ├── 1_📊_Dashboard.py           # KPI overview
    ├── 2_📁_Data_Explorer.py       # Upload & clean
    ├── 3_📈_EDA.py                 # Interactive charts
    ├── 4_🤖_Clustering.py          # ML models
    ├── 5_🎯_Results.py             # Cluster insights
    └── 6_💡_Recommendations.py     # Business actions + downloads
```

---

## 🔄 Workflow

```
Data Upload → Validation → Cleaning → EDA → Feature Engineering
    → Feature Scaling → Optimal K Selection → Clustering
    → Cluster Profiling → Business Insights → Report Export
```

---

## 📊 Sample Dataset

The app ships with a **1,000-row synthetic sales dataset** containing:

- **200 customers** across 4 regions
- **3 categories**: Technology, Furniture, Office Supplies
- **16 columns**: Order_ID, Customer_ID, Product, Category, Region, Sales, Profit, etc.
- **2 years** of order data (2022–2023)

Upload your own CSV/Excel file with at least `Sales` and `Profit` columns.

---

## 🧪 Supported Clustering Algorithms

| Algorithm | Best For | Handles Outliers |
|-----------|----------|-----------------|
| **K-Means** | Well-separated, spherical clusters | ❌ (remove beforehand) |
| **DBSCAN** | Irregular shapes, noise detection | ✅ (labels as noise) |
| **Hierarchical** | Nested cluster relationships | ❌ |

---

## 🚀 Deployment

### Streamlit Community Cloud
1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo → Deploy

### Hugging Face Spaces
1. Create a new Space (Streamlit SDK)
2. Push your code
3. Auto-deploys

---

## 📄 License

This project is licensed under the MIT License.

---

<p align="center">
  Built with ❤️ using Streamlit + scikit-learn
</p>
