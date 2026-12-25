"""Credit Risk Analysis System — Main Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

from src.config import (
    DEFAULT_HIGH_RISK_MIN,
    DEFAULT_LOW_RISK_MAX,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    THRESHOLD_STEP,
)
from src.ui_theme import inject_css, load_model_bundle_cached

st.set_page_config(
    page_title="Credit Risk Analysis System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

# Initialize centralized configurable decision thresholds once per session
if "low_risk_max" not in st.session_state:
    st.session_state["low_risk_max"] = DEFAULT_LOW_RISK_MAX
if "high_risk_min" not in st.session_state:
    st.session_state["high_risk_min"] = DEFAULT_HIGH_RISK_MIN
if "sidebar_low_slider" not in st.session_state:
    st.session_state["sidebar_low_slider"] = float(st.session_state["low_risk_max"])
if "sidebar_high_slider" not in st.session_state:
    st.session_state["sidebar_high_slider"] = float(st.session_state["high_risk_min"])


def _sync_thresholds_from_sliders() -> None:
    """Keep centralized threshold policy valid whenever a sidebar slider changes."""
    low = float(st.session_state["sidebar_low_slider"])
    high = float(st.session_state["sidebar_high_slider"])
    if low >= high:
        # Nudge high upward if possible, otherwise nudge low downward
        if low + THRESHOLD_STEP <= THRESHOLD_MAX:
            high = round(low + THRESHOLD_STEP, 2)
            st.session_state["sidebar_high_slider"] = high
        else:
            low = round(high - THRESHOLD_STEP, 2)
            st.session_state["sidebar_low_slider"] = low
    st.session_state["low_risk_max"] = low
    st.session_state["high_risk_min"] = high


def _reset_thresholds() -> None:
    """Reset both policy values and bound slider widget states to central defaults."""
    st.session_state["low_risk_max"] = DEFAULT_LOW_RISK_MAX
    st.session_state["high_risk_min"] = DEFAULT_HIGH_RISK_MIN
    st.session_state["sidebar_low_slider"] = DEFAULT_LOW_RISK_MAX
    st.session_state["sidebar_high_slider"] = DEFAULT_HIGH_RISK_MIN

# Define clean, ordered multipage navigation matching requested sidebar labels
dashboard_page = st.Page("pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True)
prediction_page = st.Page("pages/risk_prediction.py", title="Risk Prediction", icon=":material/analytics:")
analytics_page = st.Page("pages/data_analytics.py", title="Data Analytics", icon=":material/bar_chart:")
performance_page = st.Page("pages/model_performance.py", title="Model Performance", icon=":material/model_training:")
explorer_page = st.Page("pages/dataset_explorer.py", title="Dataset Explorer", icon=":material/table_view:")
about_page = st.Page("pages/about_project.py", title="About Project", icon=":material/info:")

nav = st.navigation(
    [
        dashboard_page,
        prediction_page,
        analytics_page,
        performance_page,
        explorer_page,
        about_page,
    ],
    position="sidebar",
)

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Credit Risk Analytics</div>
            <div class="sidebar-brand-sub">Banking ML Capstone</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Decision Thresholds", expanded=False):
        st.caption(
            "Single central policy driving Dashboard risk buckets and Risk Prediction loan recommendations."
        )
        st.slider(
            "Low Risk Max (Approve <)",
            min_value=THRESHOLD_MIN,
            max_value=0.60,
            step=THRESHOLD_STEP,
            key="sidebar_low_slider",
            format="%.2f",
            on_change=_sync_thresholds_from_sliders,
        )
        st.slider(
            "High Risk Min (Reject ≥)",
            min_value=round(THRESHOLD_MIN + THRESHOLD_STEP, 2),
            max_value=THRESHOLD_MAX,
            step=THRESHOLD_STEP,
            key="sidebar_high_slider",
            format="%.2f",
            on_change=_sync_thresholds_from_sliders,
        )
        low_val = float(st.session_state["low_risk_max"])
        high_val = float(st.session_state["high_risk_min"])

        st.markdown(
            f"- **Approve Loan:** `< {low_val:.0%}`\n"
            f"- **Review Manually:** `{low_val:.0%} – < {high_val:.0%}`\n"
            f"- **Reject Application:** `≥ {high_val:.0%}`"
        )
        st.button(
            "Reset Defaults",
            width="stretch",
            key="reset_thresholds_btn",
            on_click=_reset_thresholds,
        )

    # Live model status indicator
    try:
        _, meta, _ = load_model_bundle_cached()
        st.markdown(
            f"""
            <div style="margin-top:0.75rem; padding:0.65rem 0.8rem; background:#0F1B30;
                        border:1px solid #1E3354; border-radius:10px; font-size:0.78rem; color:#CBD5E1;">
                <div style="color:#22D3EE; font-weight:700; text-transform:uppercase;
                            font-size:0.68rem; letter-spacing:0.08em;">Active Model</div>
                <div style="font-weight:600; color:#F8FAFC; margin-top:2px;">{meta['model_name']}</div>
                <div>CV ROC-AUC: <strong>{meta['cv_metrics']['roc_auc_mean']:.4f}</strong></div>
                <div>Test ROC-AUC: <strong>{meta['test_metrics']['roc_auc']:.4f}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception:
        st.warning("Model artifact not found. Run `python -m src.train`.")

    st.caption("Source: UCI Statlog German Credit (ID 144)")
    st.caption("Educational predictions only — not actual bank decisions.")

nav.run()
