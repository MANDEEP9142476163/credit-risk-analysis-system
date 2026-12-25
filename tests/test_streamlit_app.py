"""Headless Streamlit AppTest QA suite covering all 6 pages, controls, and edge cases."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.config import DEFAULT_HIGH_RISK_MIN, DEFAULT_LOW_RISK_MAX

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "rel_path",
    [
        "app.py",
        "pages/dashboard.py",
        "pages/risk_prediction.py",
        "pages/data_analytics.py",
        "pages/model_performance.py",
        "pages/dataset_explorer.py",
        "pages/about_project.py",
    ],
)
def test_all_pages_render_without_exceptions_or_errors(rel_path: str):
    at = AppTest.from_file(str(ROOT / rel_path), default_timeout=45).run()
    assert not at.exception, f"Exceptions on {rel_path}: {[e.message for e in at.exception]}"
    assert not at.error, f"Errors on {rel_path}: {[e.value for e in at.error]}"


def test_sidebar_reset_defaults_actually_resets_sliders():
    # 1. Verify app.py renders both sidebar sliders and the Reset Defaults button cleanly
    at_app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    low_slider = [s for s in at_app.sidebar.slider if s.key == "sidebar_low_slider"][0]
    high_slider = [s for s in at_app.sidebar.slider if s.key == "sidebar_high_slider"][0]
    reset_btns = [b for b in at_app.sidebar.button if b.key == "reset_thresholds_btn"]
    assert low_slider.value == DEFAULT_LOW_RISK_MAX
    assert high_slider.value == DEFAULT_HIGH_RISK_MIN
    assert len(reset_btns) == 1

    # 2. Verify live slider adjustment, overlap auto-nudge, and Reset Defaults callback
    # (Using AppTest.from_function avoids Streamlit 1.69 AppTest's st.navigation rerun quirk
    # where AppTest swaps script_path to the child page after a parent sidebar interaction.)
    def _sidebar_policy_harness():
        import streamlit as st
        from src.config import (
            DEFAULT_HIGH_RISK_MIN,
            DEFAULT_LOW_RISK_MAX,
            THRESHOLD_MAX,
            THRESHOLD_MIN,
            THRESHOLD_STEP,
        )

        st.session_state.setdefault("low_risk_max", DEFAULT_LOW_RISK_MAX)
        st.session_state.setdefault("high_risk_min", DEFAULT_HIGH_RISK_MIN)
        st.session_state.setdefault("sidebar_low_slider", float(st.session_state["low_risk_max"]))
        st.session_state.setdefault("sidebar_high_slider", float(st.session_state["high_risk_min"]))

        def _sync():
            low = float(st.session_state["sidebar_low_slider"])
            high = float(st.session_state["sidebar_high_slider"])
            if low >= high:
                if low + THRESHOLD_STEP <= THRESHOLD_MAX:
                    high = round(low + THRESHOLD_STEP, 2)
                    st.session_state["sidebar_high_slider"] = high
                else:
                    low = round(high - THRESHOLD_STEP, 2)
                    st.session_state["sidebar_low_slider"] = low
            st.session_state["low_risk_max"] = low
            st.session_state["high_risk_min"] = high

        def _reset():
            st.session_state["low_risk_max"] = DEFAULT_LOW_RISK_MAX
            st.session_state["high_risk_min"] = DEFAULT_HIGH_RISK_MIN
            st.session_state["sidebar_low_slider"] = DEFAULT_LOW_RISK_MAX
            st.session_state["sidebar_high_slider"] = DEFAULT_HIGH_RISK_MIN

        with st.sidebar:
            st.slider("Low Risk Max (Approve <)", THRESHOLD_MIN, 0.60, step=THRESHOLD_STEP, key="sidebar_low_slider", on_change=_sync)
            st.slider("High Risk Min (Reject ≥)", round(THRESHOLD_MIN + THRESHOLD_STEP, 2), THRESHOLD_MAX, step=THRESHOLD_STEP, key="sidebar_high_slider", on_change=_sync)
            st.button("Reset Defaults", key="reset_thresholds_btn", on_click=_reset)

    at = AppTest.from_function(_sidebar_policy_harness, default_timeout=30).run()
    at.sidebar.slider[0].set_value(0.20).run()
    at.sidebar.slider[1].set_value(0.70).run()
    assert at.session_state["low_risk_max"] == 0.20
    assert at.session_state["high_risk_min"] == 0.70

    # Force overlap edge case (low=0.60 >= high=0.55)
    at.sidebar.slider[1].set_value(0.55).run()
    at.sidebar.slider[0].set_value(0.60).run()
    assert at.session_state["low_risk_max"] < at.session_state["high_risk_min"]

    # Reset must restore BOTH session_state policy AND bound slider widgets
    at.sidebar.button[0].click().run()
    assert at.session_state["low_risk_max"] == DEFAULT_LOW_RISK_MAX
    assert at.session_state["high_risk_min"] == DEFAULT_HIGH_RISK_MIN
    assert at.sidebar.slider[0].value == DEFAULT_LOW_RISK_MAX
    assert at.sidebar.slider[1].value == DEFAULT_HIGH_RISK_MIN


def test_risk_prediction_load_record_and_submit():
    at = AppTest.from_file(str(ROOT / "pages/risk_prediction.py"), default_timeout=45).run()
    # Change row index to 1 (Actual Bad Credit, credit_amount=5951, duration=48, age=22)
    row_input = [n for n in at.number_input if "Row Index" in n.label][0]
    row_input.set_value(1).run()

    load_btn = [b for b in at.button if "Load Record" in b.label][0]
    load_btn.click().run()
    assert not at.exception

    # Confirm form widget actually updated to row 1 values!
    amt_inp = [n for n in at.number_input if n.key == "inp_credit_amount"][0]
    dur_inp = [n for n in at.number_input if n.key == "inp_duration_months"][0]
    age_inp = [n for n in at.number_input if n.key == "inp_age_years"][0]
    assert amt_inp.value == 5951
    assert dur_inp.value == 48
    assert age_inp.value == 22

    # Submit Analyze Credit Risk
    submit_btn = [b for b in at.button if "Analyze Credit Risk" in b.label][0]
    submit_btn.click().run()
    assert not at.exception
    assert not at.error
    assert "last_prediction" in at.session_state
    assert at.session_state["last_prediction"]["prediction"]["bad_credit_probability"] == pytest.approx(0.5489, abs=1e-3)


def test_data_analytics_handles_empty_filters():
    at = AppTest.from_file(str(ROOT / "pages/data_analytics.py"), default_timeout=45).run()
    housing_ms = [m for m in at.multiselect if m.label == "Housing Category"][0]
    housing_ms.set_value([]).run()
    assert not at.exception
    assert len(at.warning) >= 1


def test_dataset_explorer_empty_filter_and_raw_toggle():
    at = AppTest.from_file(str(ROOT / "pages/dataset_explorer.py"), default_timeout=45).run()
    radio = [r for r in at.radio if r.label == "Display Format"][0]
    radio.set_value("Canonical Raw UCI Codes").run()
    assert not at.exception

    # Filter down to 0 rows
    risk_ms = [m for m in at.multiselect if m.label == "Credit Risk Class"][0]
    risk_ms.set_value([]).run()
    assert not at.exception
    assert not at.error


def test_model_performance_switches_confusion_matrix():
    at = AppTest.from_file(str(ROOT / "pages/model_performance.py"), default_timeout=45).run()
    sel = [s for s in at.selectbox if "Confusion Matrix" in s.label][0]
    sel.set_value("Logistic Regression").run()
    assert not at.exception
    assert not at.error
