"""
ML Engine — Scaling, optimal-K selection, and clustering algorithms.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


# ───────────────────── Scaling ─────────────────────

def scale_features(df: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, StandardScaler]:
    """
    Standardise selected numerical features.

    Returns
    -------
    (X_scaled, scaler)
    """
    X = df[features].values.astype(float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


# ───────────────────── Optimal K ─────────────────────

def find_optimal_k(
    X: np.ndarray,
    k_range: range = range(2, 11),
) -> dict:
    """
    Compute inertia (elbow) and silhouette scores for a range of K.

    Returns
    -------
    dict with keys: k_values, inertias, silhouette_scores, best_k_silhouette
    """
    inertias = []
    sil_scores = []
    k_values = list(k_range)

    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
        labels = km.fit_predict(X)
        inertias.append(float(km.inertia_))
        sil = silhouette_score(X, labels) if k > 1 else 0.0
        sil_scores.append(float(sil))

    best_k = k_values[int(np.argmax(sil_scores))]

    return {
        "k_values": k_values,
        "inertias": inertias,
        "silhouette_scores": sil_scores,
        "best_k_silhouette": best_k,
    }


# ───────────────────── K-Means ─────────────────────

def run_kmeans(X: np.ndarray, k: int) -> dict:
    """
    Run K-Means clustering.

    Returns dict with: labels, centers, inertia, silhouette
    """
    km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    labels = km.fit_predict(X)
    sil = silhouette_score(X, labels) if k > 1 else 0.0
    return {
        "labels": labels,
        "centers": km.cluster_centers_,
        "inertia": float(km.inertia_),
        "silhouette": float(sil),
        "algorithm": "K-Means",
    }


# ───────────────────── DBSCAN ─────────────────────

def run_dbscan(X: np.ndarray, eps: float = 0.5, min_samples: int = 5) -> dict:
    """
    Run DBSCAN clustering.

    Returns dict with: labels, n_clusters, n_noise, silhouette
    """
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X)
    n_clusters = len(set(labels) - {-1})
    n_noise = int((labels == -1).sum())
    sil = silhouette_score(X, labels) if n_clusters > 1 else -1.0
    return {
        "labels": labels,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "silhouette": float(sil),
        "algorithm": "DBSCAN",
    }


# ───────────────────── Hierarchical ─────────────────────

def run_hierarchical(X: np.ndarray, k: int) -> dict:
    """
    Run Agglomerative (Hierarchical) clustering.

    Returns dict with: labels, silhouette
    """
    agg = AgglomerativeClustering(n_clusters=k)
    labels = agg.fit_predict(X)
    sil = silhouette_score(X, labels) if k > 1 else 0.0
    return {
        "labels": labels,
        "silhouette": float(sil),
        "algorithm": "Hierarchical",
    }


# ───────────────────── PCA ─────────────────────

def reduce_pca(X: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, float]:
    """
    Reduce dimensionality with PCA.

    Returns
    -------
    (X_pca, explained_variance_ratio_sum)
    """
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)
    evr = float(pca.explained_variance_ratio_.sum())
    return X_pca, evr
