"""Configurable loan recommendation engine backed by centralized risk thresholds."""

from __future__ import annotations

from typing import Any

from src.config import (
    DEFAULT_HIGH_RISK_MIN,
    DEFAULT_LOW_RISK_MAX,
    EDUCATIONAL_DISCLAIMER,
    RiskThresholds,
)


def get_risk_bucket(
    bad_credit_probability: float,
    thresholds: RiskThresholds | None = None,
) -> dict[str, Any]:
    """Classify a predicted Bad Credit probability into Low, Medium, or High risk.

    Uses the centralized RiskThresholds configuration:
        - Low:    p < low_risk_max                  -> Approve Loan (model-based recommendation)
        - Medium: low_risk_max <= p < high_risk_min -> Review Manually
        - High:   p >= high_risk_min                -> Reject Application (model-based recommendation)
    """
    th = thresholds or RiskThresholds(DEFAULT_LOW_RISK_MAX, DEFAULT_HIGH_RISK_MIN)
    p = float(bad_credit_probability)

    if p < th.low_risk_max:
        return {
            "category": "Low Estimated Risk",
            "short_category": "Low Risk",
            "decision": "Approve Loan",
            "decision_label": "Approve Loan (Model-Based Recommendation)",
            "color": "#10B981",
            "badge_class": "badge-low",
            "summary": (
                "The applicant's estimated probability of Bad Credit falls below the configured "
                f"low-risk threshold ({th.low_risk_max:.0%}). Under standard model-based guidelines, "
                "this profile qualifies for loan approval consideration subject to routine KYC "
                "and income verification."
            ),
            "next_steps": [
                "Proceed with standard identity, income, and document verification.",
                "Offer standard interest rate and repayment schedule terms.",
                "Record final underwriting sign-off before disbursement.",
            ],
        }

    if p < th.high_risk_min:
        return {
            "category": "Medium Estimated Risk",
            "short_category": "Medium Risk",
            "decision": "Review Manually",
            "decision_label": "Review Manually",
            "color": "#F59E0B",
            "badge_class": "badge-medium",
            "summary": (
                "The applicant's estimated probability of Bad Credit falls within the moderate "
                f"band ({th.low_risk_max:.0%} to < {th.high_risk_min:.0%}). An automated decision "
                "is not recommended; escalate to a credit officer for manual underwriting review."
            ),
            "next_steps": [
                "Request recent bank statements, pay slips, and debt obligation verification.",
                "Evaluate risk mitigations such as a shorter tenure, lower amount, or guarantor.",
                "Document manual credit committee rationale for audit traceability.",
            ],
        }

    return {
        "category": "High Estimated Risk",
        "short_category": "High Risk",
        "decision": "Reject Application",
        "decision_label": "Reject Application (Model-Based Recommendation)",
        "color": "#EF4444",
        "badge_class": "badge-high",
        "summary": (
            "The applicant's estimated probability of Bad Credit meets or exceeds the configured "
            f"high-risk threshold ({th.high_risk_min:.0%}). Consistent with the UCI Statlog cost "
            "asymmetry (false negatives cost 5× more than false positives), declining or heavily "
            "restructuring this request is recommended."
        ),
        "next_steps": [
            "Decline the current loan structure or require substantial collateral/guarantor backing.",
            "Provide transparent, objective feedback on controllable factors (amount/duration).",
            "Re-evaluate only after material improvement in checking/savings reserves or credit history.",
        ],
    }


def identify_customer_risk_signals(
    customer_data: dict[str, Any],
    numeric_stats: dict[str, dict[str, float | int]] | None = None,
) -> dict[str, list[str]]:
    """Highlight transparent, rule-based risk signals and protective factors for an applicant.

    These are descriptive profile indicators grounded in UCI German Credit attributes and
    dataset medians (not causal claims).
    """
    risk_flags: list[str] = []
    strengths: list[str] = []

    checking = customer_data.get("checking_status")
    if checking == "A11":
        risk_flags.append("Negative checking account balance (< 0 DM).")
    elif checking == "A12":
        risk_flags.append("Modest checking balance (0 to < 200 DM).")
    elif checking in ("A13", "A14"):
        strengths.append(
            "Strong checking buffer (>= 200 DM / salary assignment)."
            if checking == "A13"
            else "No overdrawn checking account reported (historically lower default rate in UCI data)."
        )

    savings = customer_data.get("savings_status")
    if savings == "A61":
        risk_flags.append("Low savings reserve (< 100 DM).")
    elif savings in ("A63", "A64"):
        strengths.append("Healthy savings / bonds reserve (>= 500 DM).")

    history = customer_data.get("credit_history")
    if history in ("A30", "A31"):
        risk_flags.append("Limited or recent credit history category with elevated historical default rate.")
    elif history == "A33":
        risk_flags.append("History of past payment delay.")
    elif history == "A34":
        strengths.append("Established external/critical-account history (historically lower default rate in UCI sample).")

    emp = customer_data.get("employment_duration")
    if emp in ("A71", "A72"):
        risk_flags.append("Unemployed or short present employment (< 1 year).")
    elif emp in ("A74", "A75"):
        strengths.append("Stable employment tenure (4+ years).")

    housing = customer_data.get("housing")
    if housing == "A152":
        strengths.append("Homeowner (lower historical default rate than renting or living rent-free).")
    elif housing in ("A151", "A153"):
        risk_flags.append("Non-owner housing status (rent or rent-free).")

    other_parties = customer_data.get("other_parties")
    if other_parties == "A103":
        strengths.append("Backed by a guarantor.")
    elif other_parties == "A102":
        risk_flags.append("Co-applicant structure listed.")

    # Quantitative checks compared to actual training dataset medians when available
    duration = float(customer_data.get("duration_months", 0))
    amount = float(customer_data.get("credit_amount", 0))
    inst_rate = float(customer_data.get("installment_rate_pct", 0))

    dur_median = float(numeric_stats["duration_months"]["median"]) if numeric_stats else 18.0
    amt_median = float(numeric_stats["credit_amount"]["median"]) if numeric_stats else 2319.5

    if duration > dur_median * 1.5:
        risk_flags.append(f"Extended loan duration ({duration:.0f} mo vs. dataset median {dur_median:.0f} mo).")
    elif duration <= dur_median:
        strengths.append(f"Manageable loan duration ({duration:.0f} mo, at or below median {dur_median:.0f} mo).")

    if amount > amt_median * 1.5:
        risk_flags.append(f"High credit amount ({amount:,.0f} DM vs. dataset median {amt_median:,.0f} DM).")
    elif amount <= amt_median:
        strengths.append(f"Conservative credit amount ({amount:,.0f} DM, at or below median {amt_median:,.0f} DM).")

    if inst_rate >= 4:
        risk_flags.append("High installment-to-disposable-income burden (4% tier).")

    return {"risk_flags": risk_flags, "strengths": strengths}


def build_recommendation(
    customer_data: dict[str, Any],
    prediction: dict[str, Any],
    thresholds: RiskThresholds | None = None,
    numeric_stats: dict[str, dict[str, float | int]] | None = None,
) -> dict[str, Any]:
    """Combine model prediction, threshold policy, and profile signals into a full recommendation."""
    bucket = get_risk_bucket(prediction["bad_credit_probability"], thresholds)
    signals = identify_customer_risk_signals(customer_data, numeric_stats)
    return {
        **bucket,
        "bad_credit_probability": prediction["bad_credit_probability"],
        "good_credit_probability": prediction["good_credit_probability"],
        "risk_flags": signals["risk_flags"],
        "strengths": signals["strengths"],
        "disclaimer": EDUCATIONAL_DISCLAIMER,
    }
