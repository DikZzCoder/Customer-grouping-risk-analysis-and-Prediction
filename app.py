"""
app.py
─────────────────────────────────────────────
Streamlit frontend for Loan Risk Clustering.

Run:
    streamlit run app.py

Layout
──────
  Sidebar  — algorithm selector, model stats
  Main     — applicant form → cluster plot → risk result card

Pages / Sections
──────────────────
  1. Header
  2. Sidebar (algorithm + stats)
  3. Applicant input form
  4. Cluster visualisation  (updates on algorithm change)
  5. [Button] Check Risk Status → Result card + radar chart
"""

import sys, os
from pathlib import Path

# ── Resolve repo root absolutely — works with both `python app.py` and `streamlit run app.py` ─
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.chdir(_ROOT)   # ensures models/saved/*.pkl paths resolve correctly

import numpy as np
import streamlit as st

# ── Page config (MUST be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title      = "Loan Risk Analyser",
    page_icon       = "🏦",
    layout          = "wide",
    initial_sidebar_state = "expanded",
)

# ── Inject global CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ── */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0d0d1a 0%, #111128 60%, #0a0a18 100%);
}
[data-testid="stSidebar"] {
    background: rgba(10,10,28,0.95);
    border-right: 1px solid rgba(255,255,255,0.07);
}
[data-testid="stSidebar"] * { color: #c8cfe0 !important; }

/* ── Cards ── */
.result-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 28px 32px;
    margin-top: 10px;
}
.risk-badge {
    display: inline-block;
    padding: 6px 20px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 15px;
    letter-spacing: 0.5px;
    margin-bottom: 4px;
}
.metric-row {
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
    margin-top: 18px;
}
.metric-box {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 12px;
    padding: 14px 22px;
    min-width: 160px;
    flex: 1;
}
.metric-box .label {
    font-size: 11px;
    color: #8892a4;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 4px;
}
.metric-box .value {
    font-size: 20px;
    font-weight: 700;
    color: #e8eaf6;
}
.decision-box {
    margin-top: 20px;
    padding: 16px 22px;
    border-radius: 12px;
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.3px;
}
.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #e0e6f8;
    margin-bottom: 4px;
}
.divider {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.08);
    margin: 24px 0;
}

/* ── Slider labels ── */
[data-testid="stSlider"] label { color: #b0b8cc !important; }

/* ── Selectbox ── */
[data-testid="stSelectbox"] label { color: #b0b8cc !important; }

/* ── Metric ── */
[data-testid="stMetric"] { background: rgba(255,255,255,0.04);
    border-radius: 12px; padding: 12px; }

/* ── Primary button ── */
.stButton > button {
    background: linear-gradient(135deg, #5e35b1, #3949ab);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 12px 32px;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.5px;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.88; }

/* ── Sidebar algorithm cards ── */
[data-testid="stSidebar"] .stButton > button {
    background: rgba(255,255,255,0.06);
    color: #e2e8f0 !important;
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 18px;
    padding: 16px 22px;
    margin-bottom: 10px;
    box-shadow: 0 18px 40px rgba(0,0,0,0.08);
    text-align: left;
    transition: all 0.25s ease;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(94,53,177,0.18);
    border-color: rgba(94,53,177,0.65);
    transform: translateY(-1px);
}
[data-testid="stSidebar"] .stButton > button:focus {
    outline: 2px solid rgba(94,53,177,0.55);
}

/* ── Selected algorithm card */
.algo-selected-card {
    background: linear-gradient(135deg, #5e35b1, #2d3c92);
    border-radius: 16px;
    padding: 16px 18px;
    margin-top: 10px;
    color: #ffffff;
    text-align: center;
    font-weight: 600;
    line-height: 1.4;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  CACHED LOADER
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading trained models …")
def get_pipeline() -> dict:
    from models.pipeline import load_pipeline
    return load_pipeline()


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _risk_style(tier: str) -> tuple[str, str]:
    """Return (background_color, text_color) for a risk tier badge."""
    palette = {
        "Low Risk"      : ("#1a4731", "#2ecc71"),
        "Moderate Risk" : ("#4a3200", "#f39c12"),
        "High Risk"     : ("#4a1010", "#e74c3c"),
    }
    return palette.get(tier, ("#1e1e2e", "#e0e0e0"))


def _decision_style(tier: str) -> str:
    colors = {
        "Low Risk"      : "rgba(46,204,113,0.12)",
        "Moderate Risk" : "rgba(243,156,18,0.12)",
        "High Risk"     : "rgba(231,76,60,0.12)",
    }
    return colors.get(tier, "rgba(255,255,255,0.06)")


def _render_prediction_details(result: dict) -> None:
    import pandas as pd

    rows = [
        ("Algorithm", result["algorithm"]),
        ("Risk Tier", result["risk_tier"]),
        ("Cluster ID", result["cluster_id"]),
        ("Decision", result["decision"]),
        ("UMAP X", f"{result['umap_position'][0]:.4f}"),
        ("UMAP Y", f"{result['umap_position'][1]:.4f}"),
    ]
    table = pd.DataFrame(rows, columns=["Metric", "Value"])

    st.markdown("### 🔎 Prediction details")
    st.table(table)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    from models.pipeline  import models_exist, predict_risk, labels_for_algorithm
    from ui.input_form    import render_applicant_form, render_algorithm_selector, render_sidebar_info
    from utils.charts     import build_cluster_scatter, build_risk_donut, build_cluster_bar, build_feature_radar
    from config           import RISK_ICONS

    # ── Header ────────────────────────────────────────────────────────────
    st.markdown("""
        <div style="text-align:center; padding: 10px 0 6px;">
            <span style="font-size:44px;">🏦</span>
            <h1 style="color:#e8eaf6; font-size:36px; font-weight:800;
                       margin:6px 0 4px; letter-spacing:-0.5px;">
                Loan Risk Analyser
            </h1>
            <p style="color:#8892a4; font-size:15px; margin:0;">
                Clustering-based credit risk assessment &nbsp;·&nbsp;
                KMeans · DBSCAN · HDBSCAN · UMAP
            </p>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── Guard: models must exist ──────────────────────────────────────────
    if not models_exist():
        st.error(
            "⚠️ No trained models found.  \n"
            "Please run `python train.py` first, then refresh this page."
        )
        st.stop()

    pipeline  = get_pipeline()

    # ── Sidebar ───────────────────────────────────────────────────────────
    algorithm = render_algorithm_selector()
    render_sidebar_info(pipeline, algorithm)

    # ── Applicant Input Form ──────────────────────────────────────────────
    with st.container():
        applicant_dict = render_applicant_form()

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── Cluster Visualisation (no applicant point yet) ────────────────────
    labels, risk_labels = labels_for_algorithm(pipeline, algorithm)
    X_umap_2d           = pipeline["X_umap_2d"]

    st.markdown('<div class="section-title">🗺️ Cluster Map</div>', unsafe_allow_html=True)
    st.caption(f"UMAP 2D projection of 1,000 training applicants — coloured by risk tier ({algorithm})")

    col_scatter, col_donut = st.columns([2.2, 1], gap="medium")
    with col_scatter:
        # Will be re-rendered with new point after button click
        scatter_placeholder = st.empty()
        scatter_placeholder.plotly_chart(
            build_cluster_scatter(X_umap_2d, labels, risk_labels, algorithm),
            use_container_width=True,
        )
    with col_donut:
        st.plotly_chart(
            build_risk_donut(risk_labels, algorithm),
            use_container_width=True,
        )

    st.plotly_chart(
        build_cluster_bar(labels, risk_labels, algorithm),
        use_container_width=True,
    )

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── Risk Check Button ─────────────────────────────────────────────────
    st.markdown('<div class="section-title">🔍 Risk Assessment</div>', unsafe_allow_html=True)
    st.caption("Click the button to assess the applicant using the selected clustering model.")

    _, btn_col, _ = st.columns([1, 2, 1])
    with btn_col:
        check_clicked = st.button("⚡ Check Risk Status", use_container_width=True)

    # ── Result Card ───────────────────────────────────────────────────────
    if check_clicked:
        with st.spinner("Analysing applicant …"):
            result = predict_risk(applicant_dict, pipeline, algorithm)

        tier      = result["risk_tier"]
        cluster   = result["cluster_id"]
        decision  = result["decision"]
        umap_pos  = result["umap_position"]
        icon      = RISK_ICONS.get(tier, "")
        bg, fg    = _risk_style(tier)

        # ── Re-render scatter WITH new point highlighted ──────────────
        new_pt = result["umap_position"]
        scatter_placeholder.plotly_chart(
            build_cluster_scatter(
                X_umap_2d, labels, risk_labels, algorithm,
                new_point_2d   = new_pt,
                new_point_risk = tier,
            ),
            use_container_width=True,
        )

        # ── Result card ───────────────────────────────────────────────
        st.markdown("### 🔍 Risk Assessment Result")
        st.caption("Summary of the predicted risk, cluster assignment, and decision.")

        st.markdown(f"**{icon} {tier}**")
        cols = st.columns([1.2, 1, 1, 1])
        cols[0].metric("Risk Tier", tier)
        cols[1].metric("Cluster ID", cluster)
        cols[2].metric("Algorithm", algorithm)
        cols[3].metric("UMAP Position", f"{umap_pos[0]:.3f}, {umap_pos[1]:.3f}")

        st.markdown("---")
        st.info(f"**Decision:** {decision}")

        # ── Radar chart ───────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        _, radar_col, _ = st.columns([0.5, 3, 0.5])
        with radar_col:
            st.plotly_chart(
                build_feature_radar(applicant_dict, pipeline, cluster, algorithm),
                use_container_width=True,
            )

        # ── Expandable prediction details ──────────────────────────────
        with st.expander("🔎 Prediction details"):
            _render_prediction_details(result)


# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
