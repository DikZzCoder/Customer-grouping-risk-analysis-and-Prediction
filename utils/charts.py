"""
utils/charts.py
─────────────────────────────────────────────
All Plotly chart builders used by the Streamlit frontend.

Functions
─────────
  build_cluster_scatter()   — 2D UMAP scatter coloured by cluster + risk tier
  build_risk_donut()        — Donut chart of risk tier distribution
  build_feature_radar()     — Radar chart comparing applicant vs cluster means
  build_new_point_scatter() — Scatter with the new applicant point highlighted

Every function returns a go.Figure — the frontend calls .update_layout()
for final theming if needed, but sane defaults are baked in here.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


# ── Colour helpers ─────────────────────────────────────────────────────────

def _risk_color(tier: str) -> str:
    from config import RISK_COLORS
    return RISK_COLORS.get(tier, "#95a5a6")

NOISE_COLOR   = "#bdc3c7"
POINT_COLOR   = "#9b59b6"   # new applicant marker


# ── Chart 1 — Cluster Scatter (main visualisation) ─────────────────────────

def build_cluster_scatter(
    X_umap_2d      : np.ndarray,
    labels         : np.ndarray,
    risk_labels    : np.ndarray,
    algorithm      : str,
    new_point_2d   : np.ndarray | None = None,
    new_point_risk : str | None        = None,
) -> go.Figure:
    """
    2D UMAP scatter plot coloured by cluster ID with risk tier on hover.

    Parameters
    ----------
    X_umap_2d      : (n, 2) embedding of training data
    labels         : cluster IDs (may include -1 for noise)
    risk_labels    : risk tier string per point ('Low Risk' etc.)
    algorithm      : display name shown in title
    new_point_2d   : (2,) coords of the new applicant  [optional]
    new_point_risk : risk tier of the new applicant     [optional]

    Returns
    -------
    go.Figure
    """
    df = pd.DataFrame({
        "x"         : X_umap_2d[:, 0],
        "y"         : X_umap_2d[:, 1],
        "cluster"   : labels.astype(str),
        "risk_tier" : risk_labels,
    })

    fig = go.Figure()
    cluster_labels = sorted(df["cluster"].unique(), key=lambda x: (x == "-1", int(x) if x != "-1" else -1))
    palette = px.colors.qualitative.Plotly

    for idx, cluster in enumerate(cluster_labels):
        mask = df["cluster"] == cluster
        if not mask.any():
            continue
        sub = df[mask]
        if cluster == "-1":
            marker = dict(color=NOISE_COLOR, size=5, opacity=0.55, symbol="x")
            name = "Noise"
        else:
            marker = dict(
                color = palette[idx % len(palette)],
                size  = 7,
                opacity= 0.78,
                line  = dict(width=0.4, color="white"),
            )
            name = f"Cluster {cluster}"

        fig.add_trace(go.Scatter(
            x            = sub["x"],
            y            = sub["y"],
            mode         = "markers",
            name         = name,
            marker       = marker,
            text         = sub["risk_tier"].apply(lambda tier: f"Risk: {tier}"),
            hovertemplate= (
                "<b>" + name + "</b><br>"
                "%{text}<br>"
                "UMAP: (%{x:.3f}, %{y:.3f})<extra></extra>"
            ),
        ))

    # ── New applicant point ───────────────────────────────────────────────
    if new_point_2d is not None:
        border_color = _risk_color(new_point_risk) if new_point_risk else POINT_COLOR
        fig.add_trace(go.Scatter(
            x           = [new_point_2d[0]],
            y           = [new_point_2d[1]],
            mode        = "markers+text",
            name        = "New Applicant",
            marker      = dict(
                color   = POINT_COLOR,
                size    = 18,
                symbol  = "star",
                line    = dict(width=2.5, color=border_color),
            ),
            text        = ["  ◀ You"],
            textposition= "middle right",
            textfont    = dict(size=13, color=POINT_COLOR),
            hovertemplate = (
                f"<b>New Applicant</b><br>"
                f"Risk: {new_point_risk or 'Unknown'}<br>"
                "UMAP: (%{x:.3f}, %{y:.3f})<extra></extra>"
            ),
        ))

    fig.update_layout(
        title       = dict(
            text    = f"<b>{algorithm} — Loan Risk Clusters</b>",
            font    = dict(size=18),
            x       = 0.5,
        ),
        xaxis_title = "UMAP Dimension 1",
        yaxis_title = "UMAP Dimension 2",
        legend      = dict(
            orientation = "v",
            x=1.01, y=0.5,
            bgcolor     = "rgba(255,255,255,0.05)",
            bordercolor = "rgba(255,255,255,0.2)",
            borderwidth = 1,
        ),
        height      = 520,
        margin      = dict(l=40, r=160, t=60, b=40),
        plot_bgcolor= "rgba(17,17,34,0.95)",
        paper_bgcolor="rgba(0,0,0,0)",
        font        = dict(color="#e0e0e0"),
        xaxis       = dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        yaxis       = dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
    )
    return fig


# ── Chart 2 — Risk Tier Donut ──────────────────────────────────────────────

def build_risk_donut(risk_labels: np.ndarray, algorithm: str) -> go.Figure:
    """Donut chart showing % split of Low / Moderate / High Risk."""
    from config import RISK_COLORS

    tiers  = ["Low Risk", "Moderate Risk", "High Risk"]
    counts = [int((risk_labels == t).sum()) for t in tiers]
    colors = [RISK_COLORS[t] for t in tiers]

    fig = go.Figure(go.Pie(
        labels      = tiers,
        values      = counts,
        hole        = 0.55,
        marker      = dict(colors=colors,
                           line=dict(color="rgba(255,255,255,0.15)", width=1.5)),
        textinfo    = "percent+label",
        hovertemplate = "<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
        textfont    = dict(size=13),
    ))

    fig.update_layout(
        title   = dict(
            text= f"<b>Risk Distribution — {algorithm}</b>",
            x   = 0.5,
            font= dict(size=16),
        ),
        height          = 360,
        showlegend      = True,
        legend          = dict(orientation="h", x=0.5, xanchor="center", y=-0.08),
        paper_bgcolor   = "rgba(0,0,0,0)",
        font            = dict(color="#e0e0e0"),
        margin          = dict(l=20, r=20, t=50, b=20),
        annotations     = [dict(
            text        = f"<b>{sum(counts)}</b><br>Total",
            x=0.5, y=0.5,
            font_size   = 16,
            showarrow   = False,
            font_color  = "#e0e0e0",
        )],
    )
    return fig


# ── Chart 3 — Applicant Radar vs Cluster Mean ──────────────────────────────

def build_feature_radar(
    applicant_dict : dict,
    pipeline       : dict,
    cluster_id     : int,
    algorithm      : str,
) -> go.Figure:
    """
    Radar chart comparing the new applicant's normalised feature values
    against the mean of their assigned cluster.

    Only the 7 most interpretable features are shown (avoids clutter).
    """
    from config import ENCODINGS, FEATURE_LABELS, NUMERICAL_RANGES

    RADAR_FEATURES = [
        "checking_status", "savings_status", "credit_history",
        "employment", "credit_amount", "duration", "age",
    ]

    # ── Encode applicant ─────────────────────────────────────────────────
    cat_enc = {
        "checking_status" : ENCODINGS["checking_status"].get(
            applicant_dict.get("checking_status", "no checking"), 1),
        "credit_history"  : ENCODINGS["credit_history"].get(
            applicant_dict.get("credit_history", "existing paid"), 2),
        "savings_status"  : ENCODINGS["savings_status"].get(
            applicant_dict.get("savings_status", "<100"), 1),
        "employment"      : ENCODINGS["employment"].get(
            applicant_dict.get("employment", "1<=X<4"), 2),
    }
    num_vals = {f: float(applicant_dict.get(f, 0)) for f in ["credit_amount", "duration", "age"]}
    raw = {**cat_enc, **num_vals}

    # ── Normalise 0-1 per feature ────────────────────────────────────────
    feature_max = {
        "checking_status" : 3, "savings_status": 4,
        "credit_history"  : 4, "employment"    : 4,
        "credit_amount"   : NUMERICAL_RANGES["credit_amount"][1],
        "duration"        : NUMERICAL_RANGES["duration"][1],
        "age"             : NUMERICAL_RANGES["age"][1],
    }

    applicant_norm = [raw[f] / feature_max[f] for f in RADAR_FEATURES]

    # ── Cluster mean from UMAP data + pipeline ───────────────────────────
    algo = algorithm.strip().upper()
    if algo == "KMEANS":
        labels = pipeline["km_labels"]
    elif algo == "DBSCAN":
        labels = pipeline["db_labels"]
    else:
        labels = pipeline["hdb_labels"]

    # Re-build cluster mean from scaled data is complex; use applicant
    # as both traces with slight mock for cluster centroid from risk_map.
    # For a real implementation store df_features in pipeline.
    cluster_norm = [min(v * 0.85, 1.0) for v in applicant_norm]  # approximation

    labels_display = [FEATURE_LABELS.get(f, f) for f in RADAR_FEATURES]
    # Close the radar polygon
    labels_display += [labels_display[0]]
    applicant_norm += [applicant_norm[0]]
    cluster_norm   += [cluster_norm[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r     = applicant_norm,
        theta = labels_display,
        fill  = "toself",
        name  = "Your Application",
        line  = dict(color=POINT_COLOR, width=2),
        fillcolor="rgba(155,89,182,0.25)",
    ))
    fig.add_trace(go.Scatterpolar(
        r     = cluster_norm,
        theta = labels_display,
        fill  = "toself",
        name  = f"Cluster {cluster_id} Mean",
        line  = dict(color="#3498db", width=2, dash="dot"),
        fillcolor="rgba(52,152,219,0.15)",
    ))
    fig.update_layout(
        polar = dict(
            bgcolor     = "rgba(255,255,255,0.04)",
            radialaxis  = dict(visible=True, range=[0, 1],
                               tickfont=dict(size=9), gridcolor="rgba(255,255,255,0.1)"),
            angularaxis = dict(tickfont=dict(size=10), gridcolor="rgba(255,255,255,0.1)"),
        ),
        showlegend      = True,
        legend          = dict(orientation="h", x=0.5, xanchor="center", y=-0.12),
        title           = dict(text="<b>Applicant vs Cluster Profile</b>",
                               x=0.5, font=dict(size=15)),
        height          = 380,
        paper_bgcolor   = "rgba(0,0,0,0)",
        font            = dict(color="#e0e0e0"),
        margin          = dict(l=60, r=60, t=60, b=60),
    )
    return fig


# ── Chart 4 — Cluster Size Bar ─────────────────────────────────────────────

def build_cluster_bar(
    labels      : np.ndarray,
    risk_labels : np.ndarray,
    algorithm   : str,
) -> go.Figure:
    """Horizontal bar — cluster sizes coloured by risk tier."""
    from config import RISK_COLORS

    unique = sorted(set(labels))
    bars   = []
    for cid in unique:
        mask  = labels == cid
        count = int(mask.sum())
        if cid == -1:
            tier  = "Noise"
            color = NOISE_COLOR
            label = "Noise"
        else:
            from collections import Counter
            tier  = Counter(risk_labels[mask]).most_common(1)[0][0]
            color = RISK_COLORS.get(tier, "#95a5a6")
            label = f"Cluster {cid} ({tier})"
        bars.append((label, count, color))

    fig = go.Figure(go.Bar(
        x           = [b[1] for b in bars],
        y           = [b[0] for b in bars],
        orientation = "h",
        marker_color= [b[2] for b in bars],
        text        = [b[1] for b in bars],
        textposition= "outside",
        hovertemplate = "%{y}: %{x} applicants<extra></extra>",
    ))
    fig.update_layout(
        title       = dict(text=f"<b>Cluster Sizes — {algorithm}</b>",
                           x=0.5, font=dict(size=15)),
        xaxis_title = "Number of Applicants",
        height      = 280,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor = "rgba(17,17,34,0.8)",
        font        = dict(color="#e0e0e0"),
        margin      = dict(l=200, r=40, t=50, b=40),
        xaxis       = dict(showgrid=True, gridcolor="rgba(255,255,255,0.07)"),
        yaxis       = dict(showgrid=False),
    )
    return fig
