"""
core/clustering.py
─────────────────────────────────────────────
All three clustering algorithms with auto-tuning:

  • KMeans  — K=3 forced for interpretable Low/Moderate/High risk tiers
  • DBSCAN  — eps auto-selected via k-distance elbow plot scan
  • HDBSCAN — min_cluster_size auto-selected via silhouette scan

Each trainer returns (model, labels, metrics_dict).
"""

import logging
import numpy as np
import pandas as pd
from sklearn.cluster   import KMeans, DBSCAN, HDBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics   import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

log = logging.getLogger(__name__)


# ── Metrics helper ─────────────────────────────────────────────────────────

def compute_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    """
    Compute clustering quality metrics, ignoring noise points (label == -1).

    Returns dict with keys: silhouette, davies_bouldin, calinski_harabasz,
    n_clusters, n_noise.
    """
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = int((labels == -1).sum())
    mask       = labels != -1

    metrics = {
        "n_clusters"        : n_clusters,
        "n_noise"           : n_noise,
        "silhouette"        : None,
        "davies_bouldin"    : None,
        "calinski_harabasz" : None,
    }

    if n_clusters > 1 and mask.sum() > n_clusters:
        metrics["silhouette"]         = silhouette_score(X[mask], labels[mask])
        metrics["davies_bouldin"]     = davies_bouldin_score(X[mask], labels[mask])
        metrics["calinski_harabasz"]  = calinski_harabasz_score(X[mask], labels[mask])

    return metrics


# ── KMeans ─────────────────────────────────────────────────────────────────

def train_kmeans(X_umap_3d: np.ndarray) -> tuple:
    """
    Train KMeans with K=3 on UMAP 3D embedding.
    Assigns risk tiers based on cluster financial profiles.

    Returns
    -------
    model      : fitted KMeans
    labels     : np.ndarray (n,)  — cluster IDs
    risk_labels: np.ndarray (n,)  — 'Low Risk' / 'Moderate Risk' / 'High Risk'
    risk_map   : dict             — {cluster_id: risk_tier}
    metrics    : dict
    """
    from config import KMEANS_PARAMS

    log.info("Training KMeans …")
    model  = KMeans(**KMEANS_PARAMS)
    labels = model.fit_predict(X_umap_3d)
    metrics = compute_metrics(X_umap_3d, labels)

    log.info(
        f"KMeans: silhouette={metrics['silhouette']:.4f} | "
        f"clusters={metrics['n_clusters']} | sizes={np.bincount(labels)}"
    )
    return model, labels, metrics


def assign_risk_tiers(
    labels: np.ndarray,
    df_features: pd.DataFrame,
) -> tuple[np.ndarray, dict]:
    """
    Profile each KMeans cluster on financial risk indicators and assign
    Low / Moderate / High Risk tiers.

    Parameters
    ----------
    labels      : cluster label array from KMeans
    df_features : unscaled, encoded feature DataFrame (same row order)

    Returns
    -------
    risk_labels : np.ndarray of tier strings
    risk_map    : dict {cluster_id: tier_string}
    """
    df_p = df_features.copy()
    df_p["cluster"] = labels

    profiles = df_p.groupby("cluster").agg(
        checking_status=("checking_status", "mean"),
        credit_history =("credit_history",  "mean"),
        savings_status =("savings_status",   "mean"),
        credit_amount  =("credit_amount",    "mean"),
        employment     =("employment",       "mean"),
        duration       =("duration",         "mean"),
    )

    profiles["risk_score"] = (
        profiles["checking_status"]
        + profiles["credit_history"]
        + profiles["savings_status"]
        + profiles["employment"]
    ) - (
        profiles["credit_amount"] / 5000
        + profiles["duration"] / 30
    )

    rank_map = profiles["risk_score"].rank(ascending=False).astype(int)
    tiers    = ["Low Risk", "Moderate Risk", "High Risk"]
    risk_map = {cluster: tiers[rank - 1] for cluster, rank in rank_map.items()}

    risk_labels = np.array([risk_map[c] for c in labels])

    for k, v in sorted(risk_map.items()):
        log.info(f"  Cluster {k} → {v}")

    return risk_labels, risk_map


# ── DBSCAN ─────────────────────────────────────────────────────────────────

def _find_best_eps(X_umap_2d: np.ndarray, min_samples: int) -> float:
    """
    Scan eps values and return the one with the best silhouette score
    while producing ≥ 2 clusters.
    """
    from config import DBSCAN_EPS_RANGE

    start, stop, step = DBSCAN_EPS_RANGE
    eps_candidates    = np.arange(start, stop, step)
    best_eps, best_sil = 0.5, -1.0

    for eps_val in eps_candidates:
        labs  = DBSCAN(eps=eps_val, min_samples=min_samples, n_jobs=-1).fit_predict(X_umap_2d)
        n_cl  = len(set(labs)) - (1 if -1 in labs else 0)
        mask  = labs != -1
        if n_cl < 2 or mask.sum() <= n_cl:
            continue
        sil = silhouette_score(X_umap_2d[mask], labs[mask])
        if sil > best_sil:
            best_sil = sil
            best_eps = round(eps_val, 2)

    log.info(f"DBSCAN best eps={best_eps} (silhouette={best_sil:.4f})")
    return best_eps


def train_dbscan(X_umap_2d: np.ndarray) -> tuple:
    """
    Auto-tune and train DBSCAN on UMAP 2D embedding.

    Returns
    -------
    model   : fitted DBSCAN
    labels  : np.ndarray (n,)
    metrics : dict
    best_eps: float (stored so UI can display it)
    """
    from config import DBSCAN_MIN_SAMPLES

    best_eps = _find_best_eps(X_umap_2d, DBSCAN_MIN_SAMPLES)
    model    = DBSCAN(eps=best_eps, min_samples=DBSCAN_MIN_SAMPLES, n_jobs=-1)
    labels   = model.fit_predict(X_umap_2d)
    metrics  = compute_metrics(X_umap_2d, labels)

    log.info(
        f"DBSCAN: eps={best_eps} | clusters={metrics['n_clusters']} | "
        f"noise={metrics['n_noise']} | silhouette={metrics['silhouette']}"
    )
    return model, labels, metrics, best_eps


# ── HDBSCAN ────────────────────────────────────────────────────────────────

def _find_best_mcs(X_umap_2d: np.ndarray) -> int:
    """
    Scan min_cluster_size candidates and return the one with the best
    silhouette score while producing ≥ 2 clusters.
    """
    from config import HDBSCAN_MCS_RANGE, HDBSCAN_MIN_SAMPLES, HDBSCAN_METHOD

    best_mcs, best_sil = 30, -1.0

    for mcs in HDBSCAN_MCS_RANGE:
        labs = HDBSCAN(
            min_cluster_size       = mcs,
            min_samples            = HDBSCAN_MIN_SAMPLES,
            cluster_selection_method=HDBSCAN_METHOD,
            n_jobs=-1,
        ).fit_predict(X_umap_2d)
        n_cl = len(set(labs)) - (1 if -1 in labs else 0)
        mask = labs != -1
        if n_cl < 2 or mask.sum() <= n_cl:
            continue
        sil = silhouette_score(X_umap_2d[mask], labs[mask])
        if sil > best_sil:
            best_sil = sil
            best_mcs = mcs

    log.info(f"HDBSCAN best min_cluster_size={best_mcs} (silhouette={best_sil:.4f})")
    return best_mcs


def train_hdbscan(X_umap_2d: np.ndarray) -> tuple:
    """
    Auto-tune and train HDBSCAN on UMAP 2D embedding.

    Returns
    -------
    model    : fitted HDBSCAN
    labels   : np.ndarray (n,)
    metrics  : dict
    best_mcs : int
    """
    from config import HDBSCAN_MIN_SAMPLES, HDBSCAN_METHOD

    best_mcs = _find_best_mcs(X_umap_2d)
    model = HDBSCAN(
        min_cluster_size        = best_mcs,
        min_samples             = HDBSCAN_MIN_SAMPLES,
        cluster_selection_method= HDBSCAN_METHOD,
        n_jobs=-1,
    )
    labels  = model.fit_predict(X_umap_2d)
    metrics = compute_metrics(X_umap_2d, labels)

    log.info(
        f"HDBSCAN: min_cluster_size={best_mcs} | clusters={metrics['n_clusters']} | "
        f"noise={metrics['n_noise']} | silhouette={metrics['silhouette']}"
    )
    return model, labels, metrics, best_mcs
