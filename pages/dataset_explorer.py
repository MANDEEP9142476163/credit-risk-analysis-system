"""Dataset Explorer Page — Inspect, Filter, Audit, Upload & Export UCI German Credit Data."""

from __future__ import annotations

import streamlit as st

from src.data_loader import DatasetLoadError, inspect_dataset, load_uploaded_csv
from src.features import TARGET_COL
from src.ui_theme import (
    load_dataset_with_ui_fallback,
    render_disclaimer,
    render_kpi_card,
    render_page_hero,
)

render_page_hero(
    eyebrow="Data Transparency & Audit",
    title="Dataset Explorer",
    subtitle=(
        "Inspect the actual UCI Statlog (German Credit Data) records, filter across customer "
        "segments, audit missing values and duplicates, or upload a validated CSV."
    ),
)

loaded = load_dataset_with_ui_fallback()
if loaded is None:
    st.stop()

clean_df, decoded_df, data_meta = loaded

# Optional CSV upload override / reset controls
with st.expander("Data Source & Optional CSV Upload", expanded=False):
    st.write(
        f"**Active Source:** `{data_meta.get('source', 'unknown')}` "
        f"(`{data_meta.get('loaded_from', 'cache')}`)"
    )
    up_col, btn_col = st.columns([2.5, 1.0])
    with up_col:
        uploaded = st.file_uploader(
            "Upload custom German Credit CSV (raw UCI schema or clean schema)",
            type=["csv"],
            key="explorer_csv_upload",
        )
        if uploaded is not None:
            try:
                raw_up = load_uploaded_csv(uploaded)
                st.session_state["uploaded_raw_df"] = raw_up
                st.cache_data.clear()
                st.success(f"Loaded uploaded CSV ({len(raw_up):,} rows). Refreshing view...")
                st.rerun()
            except DatasetLoadError as exc:
                st.error(str(exc))
    with btn_col:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        if st.session_state.get("uploaded_raw_df") is not None:
            if st.button("Revert to UCI Dataset", width="stretch"):
                st.session_state["uploaded_raw_df"] = None
                st.cache_data.clear()
                st.rerun()

# View mode toggle
view_mode = st.radio(
    "Display Format",
    options=["Human-Readable Labels", "Canonical Raw UCI Codes"],
    horizontal=True,
)
active_df = decoded_df if view_mode == "Human-Readable Labels" else clean_df

# Filters panel
with st.container(border=True):
    st.markdown("**Filter Records**")
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        risk_sel = st.multiselect(
            "Credit Risk Class",
            options=[0, 1],
            default=[0, 1],
            format_func=lambda v: "0 — Good Credit" if v == 0 else "1 — Bad Credit (High Risk)",
        )
    with fc2:
        h_opts = sorted(active_df["housing"].dropna().unique().tolist())
        h_sel = st.multiselect("Housing", options=h_opts, default=h_opts)
    with fc3:
        p_opts = sorted(active_df["purpose"].dropna().unique().tolist())
        p_sel = st.multiselect("Purpose", options=p_opts, default=p_opts)
    with fc4:
        c_opts = sorted(active_df["checking_status"].dropna().unique().tolist())
        c_sel = st.multiselect("Checking Status", options=c_opts, default=c_opts)

    sc1, sc2 = st.columns(2)
    with sc1:
        age_min, age_max = int(active_df["age_years"].min()), int(active_df["age_years"].max())
        age_range = st.slider("Age Range (Years)", min_value=age_min, max_value=age_max, value=(age_min, age_max))
    with sc2:
        amt_min, amt_max = int(active_df["credit_amount"].min()), int(active_df["credit_amount"].max())
        amt_range = st.slider("Credit Amount Range (DM)", min_value=amt_min, max_value=amt_max, value=(amt_min, amt_max))

mask = (
    active_df[TARGET_COL].isin(risk_sel)
    & active_df["housing"].isin(h_sel)
    & active_df["purpose"].isin(p_sel)
    & active_df["checking_status"].isin(c_sel)
    & active_df["age_years"].between(age_range[0], age_range[1])
    & active_df["credit_amount"].between(amt_range[0], amt_range[1])
)
filtered = active_df.loc[mask].copy()

# Quality KPIs for filtered view
quality = inspect_dataset(clean_df)
m1, m2, m3, m4 = st.columns(4)
with m1:
    render_kpi_card("Filtered Rows", f"{len(filtered):,}", f"of {len(active_df):,} total", accent="cyan")
with m2:
    bad_rate_f = (filtered[TARGET_COL].mean() * 100.0) if len(filtered) else 0.0
    render_kpi_card("Filtered Bad Rate", f"{bad_rate_f:.1f}%", f"{int(filtered[TARGET_COL].sum())} bad credit", accent="high")
with m3:
    render_kpi_card("Missing Values", f"{quality['total_missing_values']}", "Across full dataset", accent="good")
with m4:
    render_kpi_card("Duplicate Rows", f"{quality['duplicate_rows']}", "Across full dataset", accent="blue")

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

st.dataframe(filtered, width="stretch", height=440)

d_col, _ = st.columns([1.0, 2.5])
with d_col:
    st.download_button(
        "Download Filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="german_credit_filtered.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )

with st.expander("Numerical Summary Statistics (Filtered Subset)", expanded=False):
    if not filtered.empty:
        st.dataframe(filtered.select_dtypes(include="number").describe().T.round(2), width="stretch")
    else:
        st.info("No rows available for summary statistics.")

with st.expander("Column Schema, Data Types & Missing Values Audit", expanded=False):
    audit_rows = [
        {
            "Column": col,
            "Dtype": str(clean_df[col].dtype),
            "Missing": int(clean_df[col].isna().sum()),
            "Unique Values": int(clean_df[col].nunique()),
        }
        for col in clean_df.columns
    ]
    st.dataframe(audit_rows, width="stretch", hide_index=True)

render_disclaimer()
