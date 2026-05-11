"""
core/data_loader.py
─────────────────────────────────────────────
Handles:
  • Downloading the German Credit dataset from OpenML
  • Ordinal encoding of categorical features
  • Feature selection (13 high-signal risk features)
  • Scaling with RobustScaler

All steps are pure functions — easy to unit-test and swap out.
"""

import logging
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)


# ── Public API ──────────────────────────────────────────────────────────────

def load_raw_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """
    Download the German Credit dataset from OpenML.

    Returns
    -------
    X_raw : pd.DataFrame  — raw feature matrix (1000 × 20)
    y     : pd.Series     — credit target (good / bad)
    """
    try:
        import openml
        log.info("Downloading German Credit dataset from OpenML …")
        dataset = openml.datasets.get_dataset("credit-g")
        X_raw, y, _, _ = dataset.get_data(
            dataset_format="dataframe",
            target=dataset.default_target_attribute,
        )
        log.info(f"Dataset loaded: {X_raw.shape}")
        return X_raw, y
    except Exception as exc:
        log.error(f"Failed to load dataset: {exc}")
        raise


def encode_features(X_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Apply ordinal encoding to categorical risk features.
    Encoding direction: 0 = highest risk, higher = safer.

    Returns a new DataFrame (does not modify input).
    """
    from config import ENCODINGS

    df = X_raw.copy()

    df["checking_status"] = df["checking_status"].map(ENCODINGS["checking_status"])
    df["credit_history"]  = df["credit_history"].map(ENCODINGS["credit_history"])
    df["savings_status"]  = df["savings_status"].map(ENCODINGS["savings_status"])
    df["employment"]      = df["employment"].map(ENCODINGS["employment"])
    df["job"]             = df["job"].map(ENCODINGS["job"])
    df["housing_risk"]    = df["housing"].map(ENCODINGS["housing"])

    return df


def select_risk_features(df_encoded: pd.DataFrame) -> pd.DataFrame:
    """
    Select the 13 high-signal financial risk features.
    Forces all columns to float64 — OpenML sometimes returns category dtype
    which breaks groupby().mean() downstream.
    Raises ValueError if any feature is missing or has nulls after conversion.
    """
    from config import RISK_FEATURES

    df_features = df_encoded[RISK_FEATURES].copy()

    # ── Force numeric — critical fix for OpenML category dtype columns ──
    for col in df_features.columns:
        df_features[col] = pd.to_numeric(df_features[col], errors="coerce")

    missing = df_features.isnull().sum()
    if missing.sum() > 0:
        raise ValueError(
            f"Null values found after encoding:\n{missing[missing > 0]}"
        )

    log.info(f"Feature matrix shape: {df_features.shape}")
    log.info(f"Dtypes after conversion: {df_features.dtypes.unique().tolist()}")
    return df_features


def scale_features(df_features: pd.DataFrame) -> tuple[np.ndarray, RobustScaler]:
    """
    Scale features using RobustScaler (robust to outliers in
    credit_amount, duration, etc.).

    Returns
    -------
    X_scaled : np.ndarray
    scaler   : fitted RobustScaler (save this for inference)
    """
    scaler   = RobustScaler()
    X_scaled = scaler.fit_transform(df_features)
    log.info(f"Scaled shape: {X_scaled.shape}")
    return X_scaled, scaler


def transform_new_applicant(applicant_dict: dict, scaler: RobustScaler) -> np.ndarray:
    """
    Encode and scale a single new applicant dict into a feature vector.

    Parameters
    ----------
    applicant_dict : dict   — raw user input from the UI
    scaler         : fitted RobustScaler

    Returns
    -------
    np.ndarray of shape (1, n_features)
    """
    from config import RISK_FEATURES, ENCODINGS

    encoded: dict = {}

    # Categorical → ordinal
    encoded["checking_status"] = ENCODINGS["checking_status"].get(
        applicant_dict.get("checking_status", "no checking"), 1
    )
    encoded["credit_history"] = ENCODINGS["credit_history"].get(
        applicant_dict.get("credit_history", "existing paid"), 2
    )
    encoded["savings_status"] = ENCODINGS["savings_status"].get(
        applicant_dict.get("savings_status", "<100"), 1
    )
    encoded["employment"] = ENCODINGS["employment"].get(
        applicant_dict.get("employment", "1<=X<4"), 2
    )
    encoded["job"] = ENCODINGS["job"].get(
        applicant_dict.get("job", "skilled"), 2
    )
    encoded["housing_risk"] = ENCODINGS["housing"].get(
        applicant_dict.get("housing", "rent"), 0
    )

    # Numerical → direct
    for col in [
        "duration", "credit_amount", "installment_commitment",
        "residence_since", "age", "existing_credits", "num_dependents",
    ]:
        encoded[col] = float(applicant_dict.get(col, 0))

    feature_vector = np.array([[encoded[f] for f in RISK_FEATURES]])
    return scaler.transform(feature_vector)


# ── Full Pipeline (convenience) ─────────────────────────────────────────────

def build_feature_matrix() -> tuple[np.ndarray, RobustScaler, pd.DataFrame]:
    """
    End-to-end: load → encode → select → scale.

    Returns
    -------
    X_scaled    : np.ndarray        — scaled feature matrix
    scaler      : RobustScaler      — fitted scaler
    df_features : pd.DataFrame      — unscaled, encoded features (for profiling)
    """
    X_raw, _ = load_raw_dataset()
    df_enc   = encode_features(X_raw)
    df_feat  = select_risk_features(df_enc)
    X_scaled, scaler = scale_features(df_feat)
    return X_scaled, scaler, df_feat
