"""
models/pipeline.py
─────────────────────────────────────────────
Model persistence and inference.

  • save_pipeline()   — serialize all artefacts to disk
  • load_pipeline()   — deserialize and return ready-to-use objects
  • predict_risk()    — score a new applicant with any algorithm

The inference path is intentionally independent of training:
  no OpenML, no UMAP fitting, no cluster scan — just load and predict.
"""

import logging
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

log = logging.getLogger(__name__)


# ── Save ───────────────────────────────────────────────────────────────────

def save_pipeline(
    scaler,
    umap_3d,
    umap_2d,
    kmeans,
    dbscan,
    hdbscan,
    risk_map: dict,
    features: list,
    X_umap_2d: np.ndarray,
    km_labels: np.ndarray,
    km_risk_labels: np.ndarray,
    db_labels: np.ndarray,
    hdb_labels: np.ndarray,
) -> None:
    """Persist all pipeline components and pre-computed embeddings to disk."""
    from config import MODEL_PATHS

    joblib.dump(scaler,        MODEL_PATHS["scaler"])
    joblib.dump(umap_3d,       MODEL_PATHS["umap_3d"])
    joblib.dump(umap_2d,       MODEL_PATHS["umap_2d"])
    joblib.dump(kmeans,        MODEL_PATHS["kmeans"])
    joblib.dump(dbscan,        MODEL_PATHS["dbscan"])
    joblib.dump(hdbscan,       MODEL_PATHS["hdbscan"])
    joblib.dump(risk_map,      MODEL_PATHS["risk_map"])
    joblib.dump(features,      MODEL_PATHS["features"])
    joblib.dump(
        {
            "X_umap_2d"     : X_umap_2d,
            "km_labels"     : km_labels,
            "km_risk_labels": km_risk_labels,
            "db_labels"     : db_labels,
            "hdb_labels"    : hdb_labels,
        },
        MODEL_PATHS["umap_data"],
    )

    log.info("All pipeline components saved.")
    for name, path in MODEL_PATHS.items():
        log.info(f"  {name:<12} → {path}")


# ── Load ───────────────────────────────────────────────────────────────────

def load_pipeline() -> dict:
    """
    Load all saved pipeline components.

    Returns a dict with keys:
      scaler, umap_3d, umap_2d, kmeans, dbscan, hdbscan,
      risk_map, features,
      X_umap_2d, km_labels, km_risk_labels, db_labels, hdb_labels
    """
    from config import MODEL_PATHS

    missing = [k for k, p in MODEL_PATHS.items() if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model files: {missing}. Run train.py first."
        )

    pipeline = {
        "scaler"   : joblib.load(MODEL_PATHS["scaler"]),
        "umap_3d"  : joblib.load(MODEL_PATHS["umap_3d"]),
        "umap_2d"  : joblib.load(MODEL_PATHS["umap_2d"]),
        "kmeans"   : joblib.load(MODEL_PATHS["kmeans"]),
        "dbscan"   : joblib.load(MODEL_PATHS["dbscan"]),
        "hdbscan"  : joblib.load(MODEL_PATHS["hdbscan"]),
        "risk_map" : joblib.load(MODEL_PATHS["risk_map"]),
        "features" : joblib.load(MODEL_PATHS["features"]),
    }

    umap_data = joblib.load(MODEL_PATHS["umap_data"])
    pipeline.update(umap_data)

    log.info("Pipeline loaded successfully.")
    return pipeline


def _cluster_risk_labels(labels: np.ndarray, km_risk_labels: np.ndarray) -> np.ndarray:
    from collections import Counter

    mapped = np.empty(labels.shape, dtype=object)
    for cluster in np.unique(labels):
        mask = labels == cluster
        if cluster == -1:
            mapped[mask] = km_risk_labels[mask]
        else:
            mapped[mask] = Counter(km_risk_labels[mask]).most_common(1)[0][0]
    return mapped


def labels_for_algorithm(pipeline: dict, algorithm: str):
    algo = algorithm.strip().upper()
    if algo == "KMEANS":
        return pipeline["km_labels"], pipeline["km_risk_labels"]
    labels = pipeline["db_labels"] if algo == "DBSCAN" else pipeline["hdb_labels"]
    return labels, _cluster_risk_labels(labels, pipeline["km_risk_labels"])


def models_exist() -> bool:
    """Return True if all model files are present on disk."""
    from config import MODEL_PATHS
    return all(Path(p).exists() for p in MODEL_PATHS.values())


# ── Inference ──────────────────────────────────────────────────────────────

def predict_risk(applicant_dict: dict, pipeline: dict, algorithm: str = "KMeans") -> dict:
    """
    Predict loan risk for a new applicant.

    Parameters
    ----------
    applicant_dict : dict   — raw UI input
    pipeline       : dict   — output of load_pipeline()
    algorithm      : str    — 'KMeans' | 'DBSCAN' | 'HDBSCAN'

    Returns
    -------
    dict with keys:
        risk_tier       : str
        cluster_id      : int
        decision        : str
        umap_position   : list [x, y]
        algorithm       : str
    """
    from core.data_loader  import transform_new_applicant
    from core.dimensionality import transform_point
    from config import RISK_DECISIONS

    # ── Scale ────────────────────────────────────────────────────────────
    x_scaled      = transform_new_applicant(applicant_dict, pipeline["scaler"])
    point_3d, point_2d = transform_point(x_scaled, pipeline["umap_3d"], pipeline["umap_2d"])

    algo = algorithm.strip().upper()

    # ── KMeans inference ─────────────────────────────────────────────────
    if algo == "KMEANS":
        cluster   = int(pipeline["kmeans"].predict(point_3d)[0])
        risk_tier = pipeline["risk_map"].get(cluster, "Moderate Risk")

    # ── DBSCAN inference — find nearest cluster in 2D ───────────────────
    elif algo == "DBSCAN":
        db_labs   = pipeline["db_labels"]
        X_2d      = pipeline["X_umap_2d"]
        cluster   = _nearest_cluster(point_2d, X_2d, db_labs)
        risk_tier = _cluster_to_risk(cluster, db_labs, pipeline["km_risk_labels"])

    # ── HDBSCAN inference — find nearest cluster in 2D ──────────────────
    elif algo == "HDBSCAN":
        hdb_labs  = pipeline["hdb_labels"]
        X_2d      = pipeline["X_umap_2d"]
        cluster   = _nearest_cluster(point_2d, X_2d, hdb_labs)
        risk_tier = _cluster_to_risk(cluster, hdb_labs, pipeline["km_risk_labels"])

    else:
        raise ValueError(f"Unknown algorithm: {algorithm}. Choose KMeans, DBSCAN, or HDBSCAN.")

    return {
        "risk_tier"    : risk_tier,
        "cluster_id"   : cluster,
        "decision"     : RISK_DECISIONS[risk_tier],
        "umap_position": point_2d[0].tolist(),
        "algorithm"    : algorithm,
    }


# ── Internal helpers ───────────────────────────────────────────────────────

def _nearest_cluster(point_2d: np.ndarray, X_2d: np.ndarray, labels: np.ndarray) -> int:
    """
    Assign a new point to the nearest labelled cluster (ignoring noise).
    Falls back to cluster 0 if all points are noise.
    """
    non_noise = labels != -1
    if not non_noise.any():
        return 0
    dists    = np.linalg.norm(X_2d[non_noise] - point_2d, axis=1)
    nearest  = np.argmin(dists)
    return int(labels[non_noise][nearest])


def _cluster_to_risk(
    cluster: int,
    algo_labels: np.ndarray,
    km_risk_labels: np.ndarray,
) -> str:
    """
    Map a DBSCAN/HDBSCAN cluster ID to a risk tier using the KMeans
    risk label of the majority of its members.
    """
    from config import RISK_LABELS

    if cluster == -1:
        return "Moderate Risk"

    mask = algo_labels == cluster
    if not mask.any():
        return "Moderate Risk"

    from collections import Counter
    tier = Counter(km_risk_labels[mask]).most_common(1)[0][0]
    return tier
