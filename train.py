"""
train.py
─────────────────────────────────────────────
Training entry point.

Run:
    python train.py

This script orchestrates:
  1. Data loading + feature engineering  (core/data_loader.py)
  2. UMAP dimensionality reduction       (core/dimensionality.py)
  3. KMeans training + risk tier mapping (core/clustering.py)
  4. DBSCAN auto-tuning + training       (core/clustering.py)
  5. HDBSCAN auto-tuning + training      (core/clustering.py)
  6. Saving all artefacts                (models/pipeline.py)

Progress is printed to stdout via logging.
"""

import sys
import logging
from pathlib import Path

# Ensure repo root is on path when run directly
sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt= "%H:%M:%S",
)
log = logging.getLogger(__name__)


def main() -> None:
    # ── 1. Data ────────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("  LOAN RISK CLUSTERING — TRAINING PIPELINE")
    from core.data_loader import build_feature_matrix
    log.info("Step 1/5 — Loading & engineering features …")
    X_scaled, scaler, df_features = build_feature_matrix()

    # ── 2. UMAP ────────────────────────────────────────────────────────────
    from core.dimensionality import fit_umap
    log.info("Step 2/5 — UMAP dimensionality reduction …")
    umap_3d, umap_2d, X_umap_3d, X_umap_2d = fit_umap(X_scaled)

    # ── 3. KMeans ─────────────────────────────────────────────────────────
    from core.clustering import train_kmeans, assign_risk_tiers
    log.info("Step 3/5 — Training KMeans (K=3) …")
    kmeans, km_labels, km_metrics = train_kmeans(X_umap_3d)
    km_risk_labels, risk_map      = assign_risk_tiers(km_labels, df_features)

    log.info(f"  Silhouette     : {km_metrics['silhouette']:.4f}")
    log.info(f"  Davies-Bouldin : {km_metrics['davies_bouldin']:.4f}")
    log.info(f"  Cluster sizes  : {[int((km_labels==k).sum()) for k in sorted(set(km_labels))]}")

    # ── 4. DBSCAN ─────────────────────────────────────────────────────────
    from core.clustering import train_dbscan
    log.info("Step 4/5 — Auto-tuning & training DBSCAN …")
    dbscan, db_labels, db_metrics, best_eps = train_dbscan(X_umap_2d)

    log.info(f"  eps            : {best_eps}")
    log.info(f"  Clusters       : {db_metrics['n_clusters']}")
    log.info(f"  Noise points   : {db_metrics['n_noise']}")
    sil = db_metrics['silhouette']
    #log.info(f"  Silhouette     : {sil:.4f} if sil else 'N/A'")
    log.info(f"  Silhouette     : {f'{sil:.4f}' if sil else 'N/A'}")

    # ── 5. HDBSCAN ────────────────────────────────────────────────────────
    from core.clustering import train_hdbscan
    log.info("Step 5/5 — Auto-tuning & training HDBSCAN …")
    hdbscan, hdb_labels, hdb_metrics, best_mcs = train_hdbscan(X_umap_2d)

    log.info(f"  min_cluster_size: {best_mcs}")
    log.info(f"  Clusters        : {hdb_metrics['n_clusters']}")
    log.info(f"  Noise points    : {hdb_metrics['n_noise']}")
    sil = hdb_metrics['silhouette']
    #log.info(f"  Silhouette      : {sil:.4f if sil else 'N/A'}")
    log.info(f"  Silhouette      : {f'{sil:.4f}' if sil else 'N/A'}")
    
    # ── 6. Save ───────────────────────────────────────────────────────────
    from pipeline import save_pipeline
    from config import RISK_FEATURES
    log.info("Saving all pipeline components …")
    save_pipeline(
        scaler         = scaler,
        umap_3d        = umap_3d,
        umap_2d        = umap_2d,
        kmeans         = kmeans,
        dbscan         = dbscan,
        hdbscan        = hdbscan,
        risk_map       = risk_map,
        features       = RISK_FEATURES,
        X_umap_2d      = X_umap_2d,
        km_labels      = km_labels,
        km_risk_labels = km_risk_labels,
        db_labels      = db_labels,
        hdb_labels     = hdb_labels,
    )

    log.info("=" * 60)
    log.info("  TRAINING COMPLETE — models saved to models/saved/")
    log.info("  Run:  streamlit run app.py")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
