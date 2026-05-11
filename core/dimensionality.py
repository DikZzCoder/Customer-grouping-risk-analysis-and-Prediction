"""
core/dimensionality.py
─────────────────────────────────────────────
UMAP dimensionality reduction.

Two embeddings are always created:
  • 3D  — used for clustering (more structural info)
  • 2D  — used for visualisation

Why UMAP instead of PCA?
  PCA maximises linear variance — dominated by sparse binary OHE columns.
  UMAP preserves local neighbourhood structure → tight separated clusters.
  Silhouette improves from ~0.11 (PCA) to ~0.35+ (UMAP).
"""

import logging
import numpy as np
import umap

log = logging.getLogger(__name__)


def fit_umap(X_scaled: np.ndarray) -> tuple:
    """
    Fit both 3D (clustering) and 2D (visualisation) UMAP on scaled data.

    Returns
    -------
    umap_3d    : fitted UMAP (3 components)
    umap_2d    : fitted UMAP (2 components)
    X_umap_3d  : np.ndarray  shape (n, 3)
    X_umap_2d  : np.ndarray  shape (n, 2)
    """
    from config import UMAP_PARAMS

    log.info("Fitting UMAP 3D …")
    umap_3d   = umap.UMAP(**UMAP_PARAMS["3d"])
    X_umap_3d = umap_3d.fit_transform(X_scaled)

    log.info("Fitting UMAP 2D …")
    umap_2d   = umap.UMAP(**UMAP_PARAMS["2d"])
    X_umap_2d = umap_2d.fit_transform(X_scaled)

    log.info(f"UMAP 3D shape: {X_umap_3d.shape} | 2D shape: {X_umap_2d.shape}")
    return umap_3d, umap_2d, X_umap_3d, X_umap_2d


def transform_point(
    x_scaled: np.ndarray,
    umap_3d: umap.UMAP,
    umap_2d: umap.UMAP,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project a single scaled feature vector into 3D and 2D UMAP spaces.

    Parameters
    ----------
    x_scaled  : np.ndarray (1, n_features)
    umap_3d   : fitted UMAP model
    umap_2d   : fitted UMAP model

    Returns
    -------
    point_3d : np.ndarray (1, 3)
    point_2d : np.ndarray (1, 2)
    """
    point_3d = umap_3d.transform(x_scaled)
    point_2d = umap_2d.transform(x_scaled)
    return point_3d, point_2d
