"""Data Analytics Page — Interactive Exploratory Data Analysis & Saved EDA Gallery."""

from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import EDA_DIR, PALETTE
from src.features import (
    CATEGORY_DISPLAY_ORDER,
    FEATURE_DISPLAY_NAMES,
    NUMERICAL_FEATURES,
    TARGET_COL,
)
from src.ui_theme import (
    apply_plotly_theme,
    load_dataset_with_ui_fallback,
    render_disclaimer,
    render_page_hero,
)

render_page_hero(
    eyebrow="Exploratory Data Analysis",
    title="Interactive Data Analytics",
    subtitle=(
        "Explore customer risk patterns across employment, housing, checking balances, savings, "
        "credit history, loan purpose, and numerical correlations using live filters."
    ),
)

loaded = load_dataset_with_ui_fallback()
if loaded is None:
    st.stop()

clean_df, decoded_df, _ = loaded

# Filter bar for interactive exploration
f1, f2, f3 = st.columns(3)
with f1:
    housing_opts = sorted(decoded_df["housing"].dropna().unique().tolist())
    sel_housing = st.multiselect("Housing Category", options=housing_opts, default=housing_opts)
with f2:
    emp_opts = [
        v for v in CATEGORY_DISPLAY_ORDER["employment_duration"]
        if v in decoded_df["employment_duration"].values
    ]
    sel_emp = st.multiselect("Employment Duration", options=emp_opts, default=emp_opts)
with f3:
    risk_filter = st.radio(
        "Credit Risk Filter",
        options=["All Customers", "Good Credit (0)", "Bad Credit (1)"],
        horizontal=True,
    )

df_f = decoded_df.copy()
clean_f = clean_df.copy()
mask = df_f["housing"].isin(sel_housing) & df_f["employment_duration"].isin(sel_emp)
if risk_filter == "Good Credit (0)":
    mask &= df_f[TARGET_COL] == 0
elif risk_filter == "Bad Credit (1)":
    mask &= df_f[TARGET_COL] == 1

df_f = df_f.loc[mask]
clean_f = clean_f.loc[mask]

if df_f.empty:
    st.warning("No records match the selected filters. Adjust filter options above.")
    st.stop()

avg_bad_rate = float(df_f[TARGET_COL].mean() * 100.0)
st.caption(f"Showing **{len(df_f):,}** of **{len(decoded_df):,}** records | Filtered Bad Credit Rate: **{avg_bad_rate:.1f}%**")

tab_dist, tab_seg, tab_corr, tab_static = st.tabs(
    ["Distributions", "Segment Risk Analysis", "Correlation Matrix", "Saved EDA Report Charts"]
)

with tab_dist:
    c1, c2 = st.columns(2)
    with c1:
        fig_age = px.histogram(
            df_f,
            x="age_years",
            color="credit_risk_label",
            barmode="overlay",
            nbins=20,
            opacity=0.72,
            color_discrete_map={"Good Credit": PALETTE["good"], "Bad Credit": PALETTE["high"]},
            labels={"age_years": "Age (Years)", "credit_risk_label": "Class"},
        )
        apply_plotly_theme(fig_age, height=370, title="Age Distribution by Credit Class")
        st.plotly_chart(fig_age, width="stretch")

    with c2:
        fig_box = px.box(
            df_f,
            x="credit_risk_label",
            y="credit_amount",
            color="credit_risk_label",
            color_discrete_map={"Good Credit": PALETTE["good"], "Bad Credit": PALETTE["high"]},
            labels={"credit_risk_label": "", "credit_amount": "Credit Amount (DM)"},
        )
        apply_plotly_theme(fig_box, height=370, title="Credit Amount Spread & Outliers")
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, width="stretch")

    fig_scatter = px.scatter(
        df_f,
        x="duration_months",
        y="credit_amount",
        color="credit_risk_label",
        opacity=0.78,
        hover_data=["age_years", "purpose", "checking_status", "housing"],
        color_discrete_map={"Good Credit": PALETTE["good"], "Bad Credit": PALETTE["high"]},
        labels={
            "duration_months": "Loan Duration (Months)",
            "credit_amount": "Credit Amount (DM)",
            "credit_risk_label": "Class",
        },
    )
    apply_plotly_theme(fig_scatter, height=400, title="Loan Duration vs. Credit Amount by Risk Class")
    st.plotly_chart(fig_scatter, width="stretch")

with tab_seg:
    segment_options = {
        "checking_status": "Checking Account Status",
        "savings_status": "Savings Account / Bonds",
        "credit_history": "Credit History",
        "employment_duration": "Employment Duration",
        "housing": "Housing Category",
        "purpose": "Purpose of Credit",
        "property_magnitude": "Property Type",
        "job": "Job / Skill Level",
    }
    chosen_col = st.selectbox(
        "Choose Categorical Segment to Analyze",
        options=list(segment_options.keys()),
        format_func=lambda k: segment_options[k],
    )
    seg_tbl = (
        df_f.groupby(chosen_col, observed=False)[TARGET_COL]
        .agg(total="count", bad_count="sum", bad_rate="mean")
        .reset_index()
    )
    seg_tbl["good_count"] = seg_tbl["total"] - seg_tbl["bad_count"]
    seg_tbl["bad_rate_pct"] = seg_tbl["bad_rate"] * 100.0
    if chosen_col in CATEGORY_DISPLAY_ORDER:
        order = [v for v in CATEGORY_DISPLAY_ORDER[chosen_col] if v in seg_tbl[chosen_col].values]
        rest = [v for v in seg_tbl[chosen_col].values if v not in order]
        seg_tbl[chosen_col] = seg_tbl[chosen_col].astype("category")
        seg_tbl[chosen_col] = seg_tbl[chosen_col].cat.set_categories(order + rest)
        seg_tbl = seg_tbl.sort_values(chosen_col)
    else:
        seg_tbl = seg_tbl.sort_values("bad_rate_pct", ascending=True)

    sc1, sc2 = st.columns(2)
    with sc1:
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Bar(name="Good Credit", x=seg_tbl[chosen_col], y=seg_tbl["good_count"], marker_color=PALETTE["good"]))
        fig_vol.add_trace(go.Bar(name="Bad Credit", x=seg_tbl[chosen_col], y=seg_tbl["bad_count"], marker_color=PALETTE["high"]))
        apply_plotly_theme(fig_vol, height=390, title=f"Volume by {segment_options[chosen_col]}")
        fig_vol.update_layout(barmode="stack", legend={"orientation": "h", "y": -0.25})
        fig_vol.update_xaxes(tickangle=-25)
        st.plotly_chart(fig_vol, width="stretch")

    with sc2:
        fig_rate = go.Figure(
            go.Bar(
                x=seg_tbl[chosen_col],
                y=seg_tbl["bad_rate_pct"],
                marker_color=[PALETTE["high"] if r >= avg_bad_rate else PALETTE["cyan"] for r in seg_tbl["bad_rate_pct"]],
                text=[f"{r:.1f}%" for r in seg_tbl["bad_rate_pct"]],
                textposition="outside",
            )
        )
        fig_rate.add_hline(y=avg_bad_rate, line_dash="dash", line_color=PALETTE["medium"], annotation_text=f"Filtered avg ({avg_bad_rate:.1f}%)")
        apply_plotly_theme(fig_rate, height=390, title=f"Bad Credit Rate by {segment_options[chosen_col]}")
        fig_rate.update_yaxes(title="Bad Credit Rate (%)", range=[0, max(seg_tbl["bad_rate_pct"].max() * 1.25, 20)])
        fig_rate.update_xaxes(tickangle=-25)
        st.plotly_chart(fig_rate, width="stretch")

    st.dataframe(
        seg_tbl.rename(
            columns={
                chosen_col: segment_options[chosen_col],
                "total": "Total Customers",
                "good_count": "Good Credit",
                "bad_count": "Bad Credit",
                "bad_rate_pct": "Bad Credit Rate (%)",
            }
        )[[segment_options[chosen_col], "Total Customers", "Good Credit", "Bad Credit", "Bad Credit Rate (%)"]]
        .assign(**{"Bad Credit Rate (%)": lambda t: t["Bad Credit Rate (%)"].round(2)}),
        width="stretch",
        hide_index=True,
    )

with tab_corr:
    corr_cols = list(NUMERICAL_FEATURES) + [TARGET_COL]
    corr_mat = clean_f[corr_cols].corr().fillna(0.0)
    labels = [FEATURE_DISPLAY_NAMES[c].replace(" (1 = Bad / High Risk)", "") for c in corr_cols]
    fig_corr = go.Figure(
        data=go.Heatmap(
            z=corr_mat.values,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, "#1D4ED8"], [0.5, "#0F1B30"], [1.0, "#EF4444"]],
            text=np.round(corr_mat.values, 2),
            texttemplate="%{text}",
            textfont={"size": 11, "color": "#F8FAFC"},
            hovertemplate="%{x} vs %{y}<br>Pearson r: %{z:.3f}<extra></extra>",
        )
    )
    apply_plotly_theme(fig_corr, height=520, title="Numerical Features & Credit Risk Correlation Heatmap")
    fig_corr.update_xaxes(tickangle=-30)
    st.plotly_chart(fig_corr, width="stretch")

with tab_static:
    st.caption("High-resolution Matplotlib/Seaborn charts exported by `python -m src.eda` into `reports/eda/`.")
    png_files = sorted(EDA_DIR.glob("*.png"))
    if not png_files:
        st.info("No saved EDA PNGs found in `reports/eda/`. Run `python -m src.eda` to generate them.")
    else:
        for i in range(0, len(png_files), 2):
            cols = st.columns(2)
            for col, img_path in zip(cols, png_files[i : i + 2]):
                with col:
                    caption = img_path.stem.replace("_", " ").title()
                    st.image(str(img_path), caption=caption, width="stretch")

render_disclaimer()
