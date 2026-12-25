"""Dashboard Home — Executive KPIs & Interactive Portfolio Risk Charts."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import PALETTE
from src.features import TARGET_COL, TARGET_SHORT_LABELS
from src.recommendations import get_risk_bucket
from src.ui_theme import (
    apply_plotly_theme,
    get_active_thresholds,
    load_dataset_with_ui_fallback,
    load_model_bundle_cached,
    render_disclaimer,
    render_kpi_card,
    render_page_hero,
    score_portfolio_probabilities,
)

render_page_hero(
    eyebrow="Executive Overview",
    title="Credit Risk Analysis System",
    subtitle=(
        "Portfolio-level credit risk monitoring, interactive analytics, and model-assisted "
        "lending insights built on the real UCI Statlog (German Credit Data) dataset."
    ),
)

loaded = load_dataset_with_ui_fallback()
if loaded is None:
    st.stop()

clean_df, decoded_df, data_meta = loaded
thresholds = get_active_thresholds()

try:
    pipeline, model_meta, _ = load_model_bundle_cached()
    model_ready = True
except FileNotFoundError as exc:
    model_ready = False
    st.warning(str(exc))

# Compute real dataset-based KPIs
total_customers = len(clean_df)
bad_customers = int(clean_df[TARGET_COL].sum())
good_customers = total_customers - bad_customers
high_risk_pct = (bad_customers / total_customers * 100.0) if total_customers else 0.0

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    render_kpi_card(
        "Total Customers",
        f"{total_customers:,}",
        f"UCI ID 144 ({data_meta.get('loaded_from', 'verified')})",
        accent="cyan",
    )
with col2:
    render_kpi_card(
        "Good Credit (Class 0)",
        f"{good_customers:,}",
        f"{good_customers / total_customers * 100:.1f}% of portfolio",
        accent="good",
    )
with col3:
    render_kpi_card(
        "Bad Credit (Class 1)",
        f"{bad_customers:,}",
        f"Positive / high-risk class",
        accent="high",
    )
with col4:
    render_kpi_card(
        "High-Risk Rate",
        f"{high_risk_pct:.1f}%",
        f"Avg loan: {clean_df['credit_amount'].mean():,.0f} DM",
        accent="medium",
    )
with col5:
    if model_ready:
        render_kpi_card(
            f"{model_meta['model_name']}",
            f"{model_meta['test_metrics']['roc_auc']:.4f}",
            f"Test ROC-AUC | CV {model_meta['cv_metrics']['roc_auc_mean']:.4f}",
            accent="blue",
        )
    else:
        render_kpi_card("Active Model", "N/A", "Train pipeline first", accent="blue")

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

# Row 1: Good vs Bad Credit Distribution + Credit Amount Analysis
left, right = st.columns([1.0, 1.35])

with left:
    dist_df = (
        decoded_df[TARGET_COL]
        .value_counts()
        .sort_index()
        .rename_axis("class")
        .reset_index(name="count")
    )
    dist_df["label"] = dist_df["class"].map(TARGET_SHORT_LABELS)
    dist_df["color"] = dist_df["class"].map({0: PALETTE["good"], 1: PALETTE["high"]})

    fig_dist = go.Figure(
        data=[
            go.Pie(
                labels=dist_df["label"],
                values=dist_df["count"],
                hole=0.58,
                marker={"colors": dist_df["color"].tolist(), "line": {"color": PALETTE["bg_primary"], "width": 2}},
                textinfo="label+percent",
                textfont={"color": PALETTE["text_primary"], "size": 12.5},
                hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig_dist.add_annotation(
        text=f"<b>{total_customers:,}</b><br><span style='font-size:11px;color:#94A3B8'>Customers</span>",
        showarrow=False,
        font={"size": 17, "color": PALETTE["text_primary"]},
    )
    apply_plotly_theme(fig_dist, height=370, title="Good vs. Bad Credit Distribution")
    st.plotly_chart(fig_dist, width="stretch")

with right:
    fig_amt = px.histogram(
        decoded_df,
        x="credit_amount",
        color="credit_risk_label",
        barmode="overlay",
        nbins=30,
        opacity=0.72,
        color_discrete_map={"Good Credit": PALETTE["good"], "Bad Credit": PALETTE["high"]},
        labels={"credit_amount": "Credit Amount (DM)", "credit_risk_label": "Credit Class", "count": "Customers"},
    )
    med_good = clean_df.loc[clean_df[TARGET_COL] == 0, "credit_amount"].median()
    med_bad = clean_df.loc[clean_df[TARGET_COL] == 1, "credit_amount"].median()
    fig_amt.add_vline(
        x=med_good,
        line_dash="dash",
        line_color=PALETTE["good"],
        annotation_text=f"Good med: {med_good:,.0f}",
        annotation_position="top right",
    )
    fig_amt.add_vline(
        x=med_bad,
        line_dash="dash",
        line_color=PALETTE["high"],
        annotation_text=f"Bad med: {med_bad:,.0f}",
        annotation_position="top left",
    )
    apply_plotly_theme(fig_amt, height=370, title="Credit Amount Distribution by Risk Class")
    st.plotly_chart(fig_amt, width="stretch")

# Row 2: Age Group Risk Analysis + Credit Purpose Distribution
col_age, col_purp = st.columns([1.0, 1.3])

with col_age:
    age_df = decoded_df.copy()
    age_df["age_group"] = pd.cut(
        age_df["age_years"],
        bins=[0, 25, 35, 45, 55, 120],
        labels=["≤ 25", "26–35", "36–45", "46–55", "56+"],
        include_lowest=True,
    ).astype(str)
    age_summary = (
        age_df.groupby("age_group", observed=False)[TARGET_COL]
        .agg(customers="count", bad_count="sum", bad_rate="mean")
        .reindex(["≤ 25", "26–35", "36–45", "46–55", "56+"])
        .reset_index()
    )
    age_summary["bad_rate_pct"] = age_summary["bad_rate"] * 100.0

    fig_age = go.Figure()
    fig_age.add_trace(
        go.Bar(
            x=age_summary["age_group"],
            y=age_summary["customers"],
            name="Customers",
            marker_color=PALETTE["blue"],
            opacity=0.78,
            yaxis="y",
            hovertemplate="Age %{x}<br>Customers: %{y}<extra></extra>",
        )
    )
    fig_age.add_trace(
        go.Scatter(
            x=age_summary["age_group"],
            y=age_summary["bad_rate_pct"],
            name="Bad Credit Rate (%)",
            mode="lines+markers+text",
            text=[f"{v:.1f}%" for v in age_summary["bad_rate_pct"]],
            textposition="top center",
            line={"color": PALETTE["cyan_light"], "width": 3},
            marker={"size": 9, "color": PALETTE["high"]},
            yaxis="y2",
            hovertemplate="Age %{x}<br>Bad Credit Rate: %{y:.1f}%<extra></extra>",
        )
    )
    apply_plotly_theme(fig_age, height=390, title="Age Group Volume & Bad Credit Rate")
    fig_age.update_layout(
        yaxis={"title": "Customers"},
        yaxis2={
            "title": "Bad Credit Rate (%)",
            "overlaying": "y",
            "side": "right",
            "range": [0, max(age_summary["bad_rate_pct"].max() * 1.35, 50)],
            "showgrid": False,
            "tickfont": {"color": PALETTE["cyan_light"]},
        },
        legend={"orientation": "h", "y": -0.20, "x": 0.02},
    )
    st.plotly_chart(fig_age, width="stretch")

with col_purp:
    purp_summary = (
        decoded_df.groupby("purpose", observed=False)[TARGET_COL]
        .agg(customers="count", bad_count="sum", bad_rate="mean")
        .reset_index()
    )
    purp_summary["bad_rate_pct"] = purp_summary["bad_rate"] * 100.0
    purp_summary = purp_summary.sort_values("bad_rate_pct", ascending=True)

    fig_purp = go.Figure(
        go.Bar(
            x=purp_summary["bad_rate_pct"],
            y=purp_summary["purpose"],
            orientation="h",
            marker_color=[
                PALETTE["high"] if r >= high_risk_pct else PALETTE["cyan"]
                for r in purp_summary["bad_rate_pct"]
            ],
            text=[f"{r:.1f}% (n={n})" for r, n in zip(purp_summary["bad_rate_pct"], purp_summary["customers"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Bad Credit Rate: %{x:.1f}%<extra></extra>",
        )
    )
    fig_purp.add_vline(
        x=high_risk_pct,
        line_dash="dash",
        line_color=PALETTE["medium"],
        annotation_text=f"Portfolio avg ({high_risk_pct:.1f}%)",
        annotation_position="top right",
    )
    apply_plotly_theme(fig_purp, height=390, title="Bad Credit Rate by Purpose of Credit")
    fig_purp.update_xaxes(title="Bad Credit Rate (%)", range=[0, purp_summary["bad_rate_pct"].max() * 1.32])
    st.plotly_chart(fig_purp, width="stretch")

# Row 3: Model-Predicted Risk Category Distribution (using centralized thresholds)
if model_ready:
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    with st.spinner("Scoring dataset records against active model and thresholds..."):
        probs = score_portfolio_probabilities(pipeline, clean_df)
    risk_df = pd.DataFrame({"probability": probs, "actual_bad": clean_df[TARGET_COL]})
    risk_df["risk_category"] = risk_df["probability"].apply(
        lambda p: get_risk_bucket(float(p), thresholds)["short_category"]
    )
    cat_order = ["Low Risk", "Medium Risk", "High Risk"]
    cat_summary = (
        risk_df.groupby("risk_category", observed=False)
        .agg(customers=("actual_bad", "count"), actual_bad_count=("actual_bad", "sum"), actual_bad_rate=("actual_bad", "mean"))
        .reindex(cat_order)
        .fillna(0)
        .reset_index()
    )
    cat_summary["actual_bad_rate_pct"] = cat_summary["actual_bad_rate"] * 100.0
    cat_summary["policy"] = [
        f"Approve (< {thresholds.low_risk_max:.0%})",
        f"Review ({thresholds.low_risk_max:.0%}–<{thresholds.high_risk_min:.0%})",
        f"Reject (≥ {thresholds.high_risk_min:.0%})",
    ]
    cat_colors = [PALETTE["good"], PALETTE["medium"], PALETTE["high"]]

    r_left, r_right = st.columns([1.2, 1.0])
    with r_left:
        fig_risk_cat = go.Figure(
            go.Bar(
                x=cat_summary["risk_category"],
                y=cat_summary["customers"],
                marker_color=cat_colors,
                text=[
                    f"{int(n):,} ({n/total_customers*100:.1f}%)"
                    for n in cat_summary["customers"]
                ],
                textposition="outside",
                customdata=cat_summary[["policy", "actual_bad_rate_pct"]].values,
                hovertemplate=(
                    "<b>%{x}</b> (%{customdata[0]})<br>"
                    "Customers: %{y:,}<br>"
                    "Actual Bad Credit Rate: %{customdata[1]:.1f}%<extra></extra>"
                ),
            )
        )
        apply_plotly_theme(
            fig_risk_cat,
            height=340,
            title=f"Model-Predicted Risk Category Distribution ({model_meta['model_name']})",
        )
        fig_risk_cat.update_yaxes(title="Customers", range=[0, max(cat_summary["customers"].max() * 1.25, 50)])
        st.plotly_chart(fig_risk_cat, width="stretch")

    with r_right:
        fig_cal = go.Figure(
            go.Bar(
                x=cat_summary["risk_category"],
                y=cat_summary["actual_bad_rate_pct"],
                marker_color=cat_colors,
                text=[f"{r:.1f}% bad" for r in cat_summary["actual_bad_rate_pct"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Observed Bad Credit Rate: %{y:.1f}%<extra></extra>",
            )
        )
        apply_plotly_theme(fig_cal, height=340, title="Observed Bad Credit Rate Inside Each Risk Band")
        fig_cal.update_yaxes(title="Observed Bad Credit Rate (%)", range=[0, 100])
        st.plotly_chart(fig_cal, width="stretch")

    st.caption(
        "Note: Model-predicted risk category distribution scores the full dataset (including training rows) "
        "to illustrate active threshold policy behavior. For unbiased out-of-sample evaluation, see **Model Performance**."
    )

render_disclaimer()
