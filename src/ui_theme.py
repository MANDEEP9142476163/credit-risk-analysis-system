"""Shared UI theme helpers, cached data/model loaders, and Plotly styling for Streamlit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DATA_DIR,
    DEFAULT_HIGH_RISK_MIN,
    DEFAULT_LOW_RISK_MAX,
    EDUCATIONAL_DISCLAIMER,
    MODELS_DIR,
    PALETTE,
    REPORTS_DIR,
    STYLES_CSS_PATH,
    RiskThresholds,
)
from src.data_loader import (
    DatasetLoadError,
    load_german_credit_raw,
    prepare_features_and_target,
    standardize_dataframe,
)
from src.features import TARGET_COL, decode_categorical_columns
from src.predict import load_model_bundle


def inject_css() -> None:
    """Inject the custom navy/white/cyan CSS stylesheet into the active Streamlit page."""
    if STYLES_CSS_PATH.exists():
        css = STYLES_CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_page_hero(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a consistent top hero header banner."""
    st.markdown(
        f"""
        <div class="page-hero">
            <div class="page-hero-eyebrow">{eyebrow}</div>
            <div class="page-hero-title">{title}</div>
            <p class="page-hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str = "",
    accent: str = "cyan",
) -> None:
    """Render a styled rounded KPI card with a colored top accent bar."""
    st.markdown(
        f"""
        <div class="kpi-card accent-{accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    """Render the mandatory educational disclaimer banner."""
    st.markdown(
        f'<div class="disclaimer-box"><strong>Note:</strong> {EDUCATIONAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    """Apply consistent dark-navy, white, blue, and cyan styling to any Plotly figure."""
    layout_kwargs: dict[str, Any] = {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(15, 27, 48, 0.92)",
        "plot_bgcolor": "rgba(11, 21, 38, 0.95)",
        "font": {"color": PALETTE["text_primary"], "family": "Inter, Segoe UI, sans-serif", "size": 12},
        "height": height,
        "margin": {"l": 24, "r": 24, "t": 54 if title else 30, "b": 28},
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": "rgba(0,0,0,0)",
            "font": {"color": PALETTE["text_secondary"], "size": 11.5},
        },
        "hoverlabel": {
            "bgcolor": "#0A1426",
            "bordercolor": PALETTE["cyan"],
            "font": {"color": PALETTE["text_primary"]},
        },
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "x": 0.02,
            "font": {"size": 15, "color": PALETTE["text_primary"]},
        }
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor="#1B2E4D", zerolinecolor="#1B2E4D", tickfont={"color": PALETTE["text_muted"]})
    fig.update_yaxes(gridcolor="#1B2E4D", zerolinecolor="#1B2E4D", tickfont={"color": PALETTE["text_muted"]})
    return fig


def get_active_thresholds() -> RiskThresholds:
    """Read the centralized risk thresholds from session state (falling back to config defaults)."""
    low = float(st.session_state.get("low_risk_max", DEFAULT_LOW_RISK_MAX))
    high = float(st.session_state.get("high_risk_min", DEFAULT_HIGH_RISK_MIN))
    if low >= high:
        low, high = DEFAULT_LOW_RISK_MAX, DEFAULT_HIGH_RISK_MIN
    return RiskThresholds(low_risk_max=low, high_risk_min=high)


@st.cache_data(show_spinner=False)
def load_dataset_cached() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load, standardize, and decode the cached/live UCI German Credit dataset.

    Note: Session-uploaded CSVs are handled outside `@st.cache_data` in
    `load_dataset_with_ui_fallback()` to prevent cross-session cache pollution.
    """
    raw_df, meta = load_german_credit_raw(data_dir=DATA_DIR)
    clean_df = standardize_dataframe(raw_df, require_target=True)
    decoded_df = decode_categorical_columns(clean_df)
    return clean_df, decoded_df, meta


def load_dataset_with_ui_fallback() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]] | None:
    """Load dataset with clear loading/error handling and CSV upload fallback (no synthetic data)."""
    try:
        if "uploaded_raw_df" in st.session_state and st.session_state["uploaded_raw_df"] is not None:
            raw_df = st.session_state["uploaded_raw_df"]
            clean_df = standardize_dataframe(raw_df, require_target=True)
            decoded_df = decode_categorical_columns(clean_df)
            return clean_df, decoded_df, {"source": "uploaded_csv", "loaded_from": "session_upload"}
        with st.spinner("Loading UCI Statlog German Credit dataset..."):
            return load_dataset_cached()
    except DatasetLoadError as exc:
        st.error(f"Dataset could not be loaded: {exc}")
        st.info(
            "Setup option: Upload the official UCI Statlog (German Credit Data, ID 144) CSV file "
            "below, or run `python -m src.data_loader` once connected to the internet. "
            "This application will never silently substitute synthetic data."
        )
        uploaded = st.file_uploader("Upload German Credit CSV", type=["csv"], key="fallback_csv_upload")
        if uploaded is not None:
            from src.data_loader import load_uploaded_csv

            try:
                raw = load_uploaded_csv(uploaded)
                st.session_state["uploaded_raw_df"] = raw
                st.cache_data.clear()
                st.rerun()
            except DatasetLoadError as uexc:
                st.error(str(uexc))
        return None


@st.cache_resource(show_spinner=False)
def load_model_bundle_cached() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load the persisted Joblib pipeline, metadata, and feature info once per server session."""
    return load_model_bundle(MODELS_DIR)


@st.cache_data(show_spinner=False)
def load_evaluation_artifacts() -> tuple[dict[str, Any], pd.DataFrame, str]:
    """Load saved evaluation JSON, comparison CSV, and classification report text."""
    eval_json_path = REPORTS_DIR / "model_evaluation.json"
    comp_csv_path = REPORTS_DIR / "model_comparison.csv"
    clf_txt_path = REPORTS_DIR / "classification_reports.txt"

    if not eval_json_path.exists() or not comp_csv_path.exists():
        raise FileNotFoundError(
            "Model evaluation reports not found in `reports/`. "
            "Run `python -m src.train` to generate them."
        )

    eval_data = json.loads(eval_json_path.read_text(encoding="utf-8"))
    comp_df = pd.read_csv(comp_csv_path)
    clf_text = clf_txt_path.read_text(encoding="utf-8") if clf_txt_path.exists() else ""
    return eval_data, comp_df, clf_text


@st.cache_data(show_spinner=False)
def score_portfolio_probabilities(_pipeline: Any, clean_df: pd.DataFrame) -> pd.Series:
    """Compute predicted Bad Credit probabilities for all dataset rows (cached)."""
    from src.features import ALL_FEATURES

    probs = _pipeline.predict_proba(clean_df[ALL_FEATURES])[:, 1]
    return pd.Series(probs, index=clean_df.index, name="bad_credit_probability")
