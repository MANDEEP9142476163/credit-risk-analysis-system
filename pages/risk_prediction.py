"""Risk Prediction Page — Dynamic Application Form, Risk Gauge & Loan Recommendation."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

from src.config import PALETTE
from src.features import (
    ALL_FEATURES,
    CATEGORY_CODE_LABELS,
    FEATURE_DISPLAY_NAMES,
    NUMERICAL_FEATURES,
    TARGET_COL,
)
from src.predict import predict_single
from src.recommendations import build_recommendation
from src.ui_theme import (
    apply_plotly_theme,
    get_active_thresholds,
    load_dataset_with_ui_fallback,
    load_model_bundle_cached,
    render_disclaimer,
    render_kpi_card,
    render_page_hero,
)

render_page_hero(
    eyebrow="Customer Scoring Engine",
    title="Customer Credit Risk Prediction",
    subtitle=(
        "Enter applicant financial and loan attributes to estimate probability of Bad Credit "
        "(high risk), inspect the visual risk gauge, and receive a threshold-based loan recommendation."
    ),
)

try:
    _, model_meta, feature_info = load_model_bundle_cached()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

thresholds = get_active_thresholds()
numeric_stats = feature_info["numeric_stats"]
cat_options = feature_info["categorical_options"]

# Optional real sample loader from UCI dataset (never fabricated records!)
loaded = load_dataset_with_ui_fallback()
clean_df = loaded[0] if loaded is not None else None

with st.expander("Optional: Pre-fill from a Real Dataset Record (for testing)", expanded=False):
    if clean_df is not None:
        sample_cols = st.columns([2.2, 1.0])
        with sample_cols[0]:
            row_idx = st.number_input(
                f"UCI Dataset Row Index (0 to {len(clean_df) - 1})",
                min_value=0,
                max_value=len(clean_df) - 1,
                value=0,
                step=1,
            )
        with sample_cols[1]:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            if st.button("Load Record into Form", width="stretch"):
                row = clean_df.iloc[int(row_idx)]
                prefill_dict = {col: row[col] for col in ALL_FEATURES}
                st.session_state["pred_prefill"] = prefill_dict
                # Update bound widget keys directly so rendered inputs reflect the loaded row
                for col in ALL_FEATURES:
                    val = row[col]
                    if col in NUMERICAL_FEATURES:
                        st.session_state[f"inp_{col}"] = int(round(float(val)))
                    else:
                        st.session_state[f"inp_{col}"] = str(val)
                actual_label = "Bad Credit (1)" if int(row[TARGET_COL]) == 1 else "Good Credit (0)"
                st.session_state["pred_prefill_note"] = f"Row #{int(row_idx)} loaded — Historical UCI label: **{actual_label}**"
                st.rerun()
        if "pred_prefill_note" in st.session_state:
            st.info(st.session_state["pred_prefill_note"])
    else:
        st.caption("Dataset unavailable; manual entry remains fully functional.")

prefill: dict[str, Any] = st.session_state.get("pred_prefill", {})


def _render_num_input(col_name: str) -> int:
    stats = numeric_stats[col_name]
    label = FEATURE_DISPLAY_NAMES.get(col_name, col_name)
    min_v = int(stats["min"])
    max_v = int(stats["max"])
    default_v = int(prefill.get(col_name, round(float(stats["median"]))))
    default_v = max(min_v, min(max_v, default_v))
    step_v = 100 if col_name == "credit_amount" else 1
    return int(
        st.number_input(
            label,
            min_value=min_v,
            max_value=max_v,
            value=default_v,
            step=step_v,
            help=f"Dataset range: {min_v:,} – {max_v:,} | Median: {stats['median']:,.1f}",
            key=f"inp_{col_name}",
        )
    )


def _render_cat_input(col_name: str) -> str:
    opts = cat_options[col_name]
    codes = [o["code"] for o in opts]
    code_to_label = {o["code"]: f"{o['label']} ({o['code']})" for o in opts}
    label = FEATURE_DISPLAY_NAMES.get(col_name, col_name)
    default_code = str(prefill.get(col_name, codes[0]))
    default_idx = codes.index(default_code) if default_code in codes else 0
    return str(
        st.selectbox(
            label,
            options=codes,
            index=default_idx,
            format_func=lambda c, m=code_to_label: m.get(c, c),
            key=f"inp_{col_name}",
        )
    )


st.markdown(
    f"""
    <div style="font-size:0.86rem; color:#CBD5E1; margin-bottom:0.85rem;">
        Active policy thresholds (configurable in sidebar → <strong>Decision Thresholds</strong>):
        <span class="risk-badge badge-low">Approve &lt; {thresholds.low_risk_max:.0%}</span>
        <span class="risk-badge badge-medium">Review {thresholds.low_risk_max:.0%}–&lt;{thresholds.high_risk_min:.0%}</span>
        <span class="risk-badge badge-high">Reject ≥ {thresholds.high_risk_min:.0%}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Group all 20 actual dataset features cleanly into logical banking sections
customer_input: dict[str, Any] = {}

with st.form("credit_risk_application_form"):
    st.markdown("#### 1. Loan Request & Financial Profile")
    r1 = st.columns(3)
    with r1[0]:
        customer_input["credit_amount"] = _render_num_input("credit_amount")
        customer_input["checking_status"] = _render_cat_input("checking_status")
    with r1[1]:
        customer_input["duration_months"] = _render_num_input("duration_months")
        customer_input["savings_status"] = _render_cat_input("savings_status")
    with r1[2]:
        customer_input["purpose"] = _render_cat_input("purpose")
        customer_input["installment_rate_pct"] = _render_num_input("installment_rate_pct")

    st.markdown("#### 2. Credit History & Existing Obligations")
    r2 = st.columns(3)
    with r2[0]:
        customer_input["credit_history"] = _render_cat_input("credit_history")
        customer_input["existing_credits_count"] = _render_num_input("existing_credits_count")
    with r2[1]:
        customer_input["other_payment_plans"] = _render_cat_input("other_payment_plans")
    with r2[2]:
        customer_input["other_parties"] = _render_cat_input("other_parties")

    st.markdown("#### 3. Employment, Stability & Assets")
    r3 = st.columns(3)
    with r3[0]:
        customer_input["employment_duration"] = _render_cat_input("employment_duration")
        customer_input["job"] = _render_cat_input("job")
    with r3[1]:
        customer_input["housing"] = _render_cat_input("housing")
        customer_input["residence_since_years"] = _render_num_input("residence_since_years")
    with r3[2]:
        customer_input["property_magnitude"] = _render_cat_input("property_magnitude")

    st.markdown("#### 4. Applicant Demographics & Profile")
    r4 = st.columns(4)
    with r4[0]:
        customer_input["age_years"] = _render_num_input("age_years")
    with r4[1]:
        customer_input["personal_status_sex"] = _render_cat_input("personal_status_sex")
    with r4[2]:
        customer_input["num_dependents"] = _render_num_input("num_dependents")
    with r4[3]:
        customer_input["own_telephone"] = _render_cat_input("own_telephone")
        customer_input["foreign_worker"] = _render_cat_input("foreign_worker")

    submitted = st.form_submit_button("Analyze Credit Risk", type="primary", width="stretch")

if submitted:
    # Validate all required fields strictly against feature_info bounds
    validation_errors: list[str] = []
    for num_col in NUMERICAL_FEATURES:
        val = customer_input.get(num_col)
        s = numeric_stats[num_col]
        if val is None or not (float(s["min"]) <= float(val) <= float(s["max"])):
            validation_errors.append(
                f"{FEATURE_DISPLAY_NAMES[num_col]} must be between {s['min']} and {s['max']}."
            )
    for cat_col, opts in cat_options.items():
        valid_codes = {o["code"] for o in opts}
        if str(customer_input.get(cat_col)) not in valid_codes:
            validation_errors.append(f"Invalid option selected for {FEATURE_DISPLAY_NAMES[cat_col]}.")

    if validation_errors:
        for err in validation_errors:
            st.error(err)
        st.stop()

    with st.spinner("Running credit risk model inference..."):
        try:
            pred = predict_single(customer_input, threshold=thresholds.high_risk_min)
            rec = build_recommendation(
                customer_input,
                pred,
                thresholds=thresholds,
                numeric_stats=numeric_stats,
            )
            st.session_state["last_prediction"] = {
                "customer_input": dict(customer_input),
                "prediction": pred,
                "recommendation": rec,
            }
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.stop()

# Re-evaluate recommendation dynamically if thresholds changed in sidebar
if "last_prediction" in st.session_state:
    stored = st.session_state["last_prediction"]
    c_in = stored["customer_input"]
    pred = stored["prediction"]
    rec = build_recommendation(c_in, pred, thresholds=thresholds, numeric_stats=numeric_stats)

    bad_pct = pred["bad_credit_probability"] * 100.0
    good_pct = pred["good_credit_probability"] * 100.0
    is_high_bin = pred["bad_credit_probability"] >= thresholds.high_risk_min
    binary_label = "High Risk (Bad Credit)" if is_high_bin else (
        "Moderate Risk" if pred["bad_credit_probability"] >= thresholds.low_risk_max else "Low Risk (Good Credit)"
    )

    st.markdown("---")
    st.markdown("### Assessment Results")

    # KPI summary row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        accent = "high" if rec["short_category"] == "High Risk" else (
            "medium" if rec["short_category"] == "Medium Risk" else "good"
        )
        render_kpi_card("Risk Category", rec["short_category"], binary_label, accent=accent)
    with k2:
        render_kpi_card("Bad-Credit Probability", f"{bad_pct:.1f}%", "Positive class (Default/Bad)", accent="high")
    with k3:
        render_kpi_card("Est. Good-Credit Prob.", f"{good_pct:.1f}%", "Complement (1 − P[Bad])", accent="good")
    with k4:
        render_kpi_card("Model Used", pred["model_name"], f"Reject cutoff: ≥ {thresholds.high_risk_min:.0%}", accent="cyan")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    g_col, rec_col = st.columns([1.05, 1.25])

    with g_col:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=bad_pct,
                number={"suffix": "%", "font": {"size": 40, "color": PALETTE["text_primary"]}},
                title={"text": "Estimated Bad-Credit Probability", "font": {"size": 15, "color": PALETTE["text_secondary"]}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": PALETTE["text_muted"]},
                    "bar": {"color": rec["color"], "thickness": 0.28},
                    "bgcolor": "#0A1426",
                    "borderwidth": 1,
                    "bordercolor": "#1E3354",
                    "steps": [
                        {"range": [0, thresholds.low_risk_max * 100], "color": "rgba(16, 185, 129, 0.24)"},
                        {"range": [thresholds.low_risk_max * 100, thresholds.high_risk_min * 100], "color": "rgba(245, 158, 11, 0.24)"},
                        {"range": [thresholds.high_risk_min * 100, 100], "color": "rgba(239, 68, 68, 0.26)"},
                    ],
                    "threshold": {
                        "line": {"color": "#F8FAFC", "width": 3},
                        "thickness": 0.80,
                        "value": thresholds.high_risk_min * 100,
                    },
                },
            )
        )
        apply_plotly_theme(fig_gauge, height=340)
        fig_gauge.update_layout(margin={"l": 26, "r": 26, "t": 44, "b": 20})
        st.plotly_chart(fig_gauge, width="stretch")

    with rec_col:
        banner_variant = "low" if rec["short_category"] == "Low Risk" else (
            "medium" if rec["short_category"] == "Medium Risk" else "high"
        )
        st.markdown(
            f"""
            <div class="rec-banner {banner_variant}">
                <span class="risk-badge {rec['badge_class']}">{rec['category']}</span>
                <div class="rec-title">{rec['decision_label']}</div>
                <p class="rec-text">{rec['summary']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Suggested Next Steps**")
        for step in rec["next_steps"]:
            st.markdown(f"- {step}")

    # Risk Signals & Key Customer Attributes
    sig1, sig2 = st.columns(2)
    with sig1:
        st.markdown("##### Observed Risk Signals")
        if rec["risk_flags"]:
            for flag in rec["risk_flags"]:
                st.markdown(f"- ⚠️ {flag}")
        else:
            st.markdown("- No major rule-based risk flags triggered.")
    with sig2:
        st.markdown("##### Protective Financial Strengths")
        if rec["strengths"]:
            for s_item in rec["strengths"]:
                st.markdown(f"- ✅ {s_item}")
        else:
            st.markdown("- Limited protective indicators in current profile.")

    with st.expander("Submitted Customer Application Summary", expanded=True):
        summary_rows = []
        for col in ALL_FEATURES:
            raw_v = c_in[col]
            if col in CATEGORY_CODE_LABELS:
                display_v = f"{CATEGORY_CODE_LABELS[col].get(str(raw_v), raw_v)} ({raw_v})"
            else:
                display_v = f"{raw_v:,}" if col == "credit_amount" else str(raw_v)
            summary_rows.append({"Feature": FEATURE_DISPLAY_NAMES.get(col, col), "Value": display_v})
        st.dataframe(summary_rows, width="stretch", hide_index=True)

render_disclaimer()
