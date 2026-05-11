"""
config.py
─────────────────────────────────────────────
Central configuration for the Loan Risk Clustering application.
All constants, paths, feature definitions, and UI settings live here.
Change anything once — it propagates everywhere.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
MODELS_DIR  = BASE_DIR / "models" / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATHS = {
    "scaler"   : MODELS_DIR / "loan_risk_scaler.pkl",
    "umap_3d"  : MODELS_DIR / "loan_risk_umap3d.pkl",
    "umap_2d"  : MODELS_DIR / "loan_risk_umap2d.pkl",
    "kmeans"   : MODELS_DIR / "loan_risk_kmeans.pkl",
    "dbscan"   : MODELS_DIR / "loan_risk_dbscan.pkl",
    "hdbscan"  : MODELS_DIR / "loan_risk_hdbscan.pkl",
    "risk_map" : MODELS_DIR / "loan_risk_map.pkl",
    "features" : MODELS_DIR / "loan_risk_features.pkl",
    "umap_data": MODELS_DIR / "loan_risk_umap_data.pkl",   # stores X_umap_2d, labels, risk_labels
}

# ── Reproducibility ────────────────────────────────────────────────────────
RANDOM_STATE = 42

# ── Risk Labels & Colours ──────────────────────────────────────────────────
RISK_LABELS = {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk"}

RISK_COLORS = {
    "Low Risk"      : "#2ecc71",
    "Moderate Risk" : "#f39c12",
    "High Risk"     : "#e74c3c",
}

RISK_DECISIONS = {
    "Low Risk"      : "APPROVE — Low default probability. Standard terms applicable.",
    "Moderate Risk" : "REVIEW   — Moderate risk. Consider collateral or co-applicant.",
    "High Risk"     : "DECLINE — High default probability. Manual review required.",
}

RISK_ICONS = {
    "Low Risk"      : "✅",
    "Moderate Risk" : "⚠️",
    "High Risk"     : "❌",
}

# ── Feature List (13 high-signal features) ─────────────────────────────────
RISK_FEATURES = [
    "checking_status",
    "savings_status",
    "credit_amount",
    "duration",
    "installment_commitment",
    "credit_history",
    "existing_credits",
    "employment",
    "age",
    "residence_since",
    "job",
    "housing_risk",
    "num_dependents",
]

# ── Categorical Encodings (raw label → numeric, risk-ordered) ──────────────
ENCODINGS = {
    "checking_status": {
        "<0"           : 0,
        "0<=X<200"     : 1,
        ">=200"        : 2,
        "no checking"  : 3,
    },
    "credit_history": {
        "critical/other existing credit" : 0,
        "delayed previously"             : 1,
        "existing paid"                  : 2,
        "all paid"                       : 3,
        "no credits/all paid"            : 4,
    },
    "savings_status": {
        "no known savings" : 0,
        "<100"             : 1,
        "100<=X<500"       : 2,
        "500<=X<1000"      : 3,
        ">=1000"           : 4,
    },
    "employment": {
        "unemployed" : 0,
        "<1"         : 1,
        "1<=X<4"     : 2,
        "4<=X<7"     : 3,
        ">=7"        : 4,
    },
    "job": {
        "unemp/unskilled non res"      : 0,
        "unskilled resident"           : 1,
        "skilled"                      : 2,
        "high qualif/self emp/mgmt"    : 3,
    },
    "housing": {
        "rent"     : 0,
        "for free" : 1,
        "own"      : 2,
    },
}

# ── Numerical Feature Ranges (min, max, default, step) ────────────────────
NUMERICAL_RANGES = {
    "duration"              : (4,   72,   24,   1),
    "credit_amount"         : (250, 18424, 3000, 50),
    "installment_commitment": (1,   4,    2,    1),
    "residence_since"       : (1,   4,    2,    1),
    "age"                   : (18,  80,   35,   1),
    "existing_credits"      : (1,   4,    1,    1),
    "num_dependents"        : (1,   2,    1,    1),
}

# ── UMAP Hyperparameters ────────────────────────────────────────────────────
UMAP_PARAMS = {
    "3d": dict(n_components=3, n_neighbors=20, min_dist=0.05,
               metric="euclidean", random_state=RANDOM_STATE),
    "2d": dict(n_components=2, n_neighbors=20, min_dist=0.05,
               metric="euclidean", random_state=RANDOM_STATE),
}

# ── KMeans Hyperparameters ─────────────────────────────────────────────────
KMEANS_PARAMS = dict(
    n_clusters=3, init="k-means++", n_init=30,
    max_iter=500, random_state=RANDOM_STATE
)

# ── DBSCAN Hyperparameters (auto-tuned at train time) ─────────────────────
DBSCAN_MIN_SAMPLES   = 5
DBSCAN_EPS_RANGE     = (0.2, 1.2, 0.1)   # start, stop, step

# ── HDBSCAN Hyperparameters (auto-tuned at train time) ────────────────────
HDBSCAN_MIN_SAMPLES  = 5
HDBSCAN_MCS_RANGE    = [10, 15, 20, 25, 30, 40, 50]
HDBSCAN_METHOD       = "leaf"

# ── UI Labels ──────────────────────────────────────────────────────────────
FEATURE_LABELS = {
    "checking_status"       : "Checking Account Status",
    "credit_history"        : "Credit History",
    "savings_status"        : "Savings Status",
    "employment"            : "Employment Duration",
    "job"                   : "Job Type",
    "housing"               : "Housing",
    "duration"              : "Loan Duration (months)",
    "credit_amount"         : "Credit Amount (DM)",
    "installment_commitment": "Installment Commitment (%)",
    "residence_since"       : "Residence Since (years)",
    "age"                   : "Age (years)",
    "existing_credits"      : "Existing Credits",
    "num_dependents"        : "Number of Dependents",
}
