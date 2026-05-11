"""
ui/input_form.py
─────────────────────────────────────────────
Streamlit input widget builders for the applicant data-collection form.

  render_applicant_form() — renders all widgets, returns raw applicant dict

Design rules:
  • Categorical columns  → st.selectbox  with ordered options
  • Numerical columns    → st.slider     with (min, max, default, step) from config
  • All labels come from FEATURE_LABELS  (single source of truth)
  • Returns a plain dict ready to pass to predict_risk() or transform_new_applicant()
"""

import streamlit as st
from models.pipeline import labels_for_algorithm


def render_applicant_form() -> dict:
    """
    Render the applicant data-collection form inside a two-column layout.

    Returns
    -------
    dict  — raw user input keyed by feature name
    """
    from config import ENCODINGS, NUMERICAL_RANGES, FEATURE_LABELS

    applicant: dict = {}

    # ── Section header ────────────────────────────────────────────────────
    st.markdown("### 📋 Applicant Information")
    st.caption("Fill in the applicant details below. Categorical fields use ordered dropdowns. Numerical fields are range-limited.")

    # ── Row 1 — Financial profile ─────────────────────────────────────────
    st.markdown("#### 💳 Financial Profile")
    c1, c2, c3 = st.columns(3)

    with c1:
        applicant["checking_status"] = st.selectbox(
            label   = FEATURE_LABELS["checking_status"],
            options = list(ENCODINGS["checking_status"].keys()),
            index   = 1,
            help    = "Current balance in checking account. '<0' = overdrawn (highest risk).",
        )

    with c2:
        applicant["savings_status"] = st.selectbox(
            label   = FEATURE_LABELS["savings_status"],
            options = list(ENCODINGS["savings_status"].keys()),
            index   = 1,
            help    = "Total savings balance. 'no known savings' = highest risk.",
        )

    with c3:
        applicant["credit_history"] = st.selectbox(
            label   = FEATURE_LABELS["credit_history"],
            options = list(ENCODINGS["credit_history"].keys()),
            index   = 2,
            help    = "Past credit repayment behaviour.",
        )

    # ── Row 2 — Loan details ───────────────────────────────────────────────
    st.markdown("#### 🏦 Loan Details")
    c4, c5, c6 = st.columns(3)

    with c4:
        mn, mx, df, st_ = NUMERICAL_RANGES["credit_amount"]
        applicant["credit_amount"] = st.slider(
            label = FEATURE_LABELS["credit_amount"],
            min_value=mn, max_value=mx, value=df, step=st_,
            help  = f"Requested loan amount in Deutschmarks. Range: {mn:,} – {mx:,} DM.",
        )

    with c5:
        mn, mx, df, st_ = NUMERICAL_RANGES["duration"]
        applicant["duration"] = st.slider(
            label = FEATURE_LABELS["duration"],
            min_value=mn, max_value=mx, value=df, step=st_,
            help  = f"Loan repayment period in months. Range: {mn}–{mx} months.",
        )

    with c6:
        mn, mx, df, st_ = NUMERICAL_RANGES["installment_commitment"]
        applicant["installment_commitment"] = st.slider(
            label = FEATURE_LABELS["installment_commitment"],
            min_value=mn, max_value=mx, value=df, step=st_,
            help  = "Instalment as % of disposable income. 1 = low burden, 4 = high burden.",
        )

    # ── Row 3 — Employment & Personal ─────────────────────────────────────
    st.markdown("#### 👤 Employment & Personal")
    c7, c8, c9 = st.columns(3)

    with c7:
        applicant["employment"] = st.selectbox(
            label   = FEATURE_LABELS["employment"],
            options = list(ENCODINGS["employment"].keys()),
            index   = 2,
            help    = "Years at current employer. 'unemployed' = highest risk.",
        )

    with c8:
        applicant["job"] = st.selectbox(
            label   = FEATURE_LABELS["job"],
            options = list(ENCODINGS["job"].keys()),
            index   = 2,
            help    = "Occupation level. 'unemp/unskilled non res' = lowest income stability.",
        )

    with c9:
        applicant["housing"] = st.selectbox(
            label   = FEATURE_LABELS["housing"],
            options = list(ENCODINGS["housing"].keys()),
            index   = 0,
            help    = "Current housing arrangement. 'own' = most stable.",
        )

    # ── Row 4 — Residency & Dependants ────────────────────────────────────
    c10, c11, c12, c13 = st.columns(4)

    with c10:
        mn, mx, df, st_ = NUMERICAL_RANGES["age"]
        applicant["age"] = st.slider(
            label = FEATURE_LABELS["age"],
            min_value=mn, max_value=mx, value=df, step=st_,
            help  = f"Applicant's age. Range: {mn}–{mx} years.",
        )

    with c11:
        mn, mx, df, st_ = NUMERICAL_RANGES["residence_since"]
        applicant["residence_since"] = st.slider(
            label = FEATURE_LABELS["residence_since"],
            min_value=mn, max_value=mx, value=df, step=st_,
            help  = "Years at current address. 1 = recent mover, 4 = long-term resident.",
        )

    with c12:
        mn, mx, df, st_ = NUMERICAL_RANGES["existing_credits"]
        applicant["existing_credits"] = st.slider(
            label = FEATURE_LABELS["existing_credits"],
            min_value=mn, max_value=mx, value=df, step=st_,
            help  = "Number of existing open credit lines at this bank.",
        )

    with c13:
        mn, mx, df, st_ = NUMERICAL_RANGES["num_dependents"]
        applicant["num_dependents"] = st.slider(
            label = FEATURE_LABELS["num_dependents"],
            min_value=mn, max_value=mx, value=df, step=st_,
            help  = "Number of financial dependants (self or others).",
        )

    return applicant


def render_algorithm_selector() -> str:
    """
    Algorithm selector buttons in the sidebar.

    Returns
    -------
    str — 'KMeans' | 'DBSCAN' | 'HDBSCAN'
    """
    st.sidebar.markdown("## ⚙️ Algorithm")
    if "selected_algorithm" not in st.session_state:
        st.session_state.selected_algorithm = "KMeans"

    algorithm_colors = {
        "KMeans": "#5e35b1",
        "DBSCAN": "#16a085",
        "HDBSCAN": "#d35400",
    }

    for label in ["KMeans", "DBSCAN", "HDBSCAN"]:
        if st.sidebar.button(label, key=f"algo_{label}", use_container_width=True):
            st.session_state.selected_algorithm = label

    selected_color = algorithm_colors.get(st.session_state.selected_algorithm, "#5e35b1")
    st.sidebar.markdown(
        f"<div style='background:{selected_color}; border-radius:16px; padding:16px 18px; margin-top:10px; color:#fff; font-weight:700; text-align:center;'>"
        f"Selected algorithm:<br><span style='font-size:18px;'>{st.session_state.selected_algorithm}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Choose an algorithm card to update charts and cluster stats.")
    return st.session_state.selected_algorithm


def render_sidebar_info(pipeline: dict, algorithm: str) -> None:
    """Render model metadata and cluster statistics in the sidebar."""
    from config import RISK_COLORS

    st.sidebar.markdown("---")
    st.sidebar.markdown("## 📊 Model Statistics")

    labels, risk_labels = labels_for_algorithm(pipeline, algorithm)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = int((labels == -1).sum())

    st.sidebar.metric("Training Samples", f"{len(labels):,}")
    st.sidebar.metric("Clusters", n_clusters)
    if n_noise > 0:
        st.sidebar.metric("Noise Points", n_noise)

    st.sidebar.markdown("**Risk Distribution**")
    for tier in ["Low Risk", "Moderate Risk", "High Risk"]:
        count = int((risk_labels == tier).sum())
        pct   = count / len(risk_labels) * 100
        color = RISK_COLORS[tier]
        st.sidebar.markdown(
            f'<span style="color:{color}">● {tier}</span>  '
            f'**{count}** ({pct:.1f}%)',
            unsafe_allow_html=True,
        )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Dataset:** German Credit (OpenML)\n\n"
        "**Features:** 13 risk-signal features\n\n"
        "**Reduction:** UMAP → 2D / 3D"
    )
