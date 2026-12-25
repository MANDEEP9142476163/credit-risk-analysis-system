"""Centralized configuration for the Credit Risk Analysis System UI and decision logic.

Decision thresholds are defined here as the single source of truth so that the
Dashboard, Risk Prediction, Recommendation Engine, and sidebar controls remain
consistent across the entire application.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
EDA_DIR = REPORTS_DIR / "eda"
EVAL_DIR = REPORTS_DIR / "evaluation"
ASSETS_DIR = PROJECT_ROOT / "assets"
STYLES_CSS_PATH = ASSETS_DIR / "styles.css"

# Centralized default probability thresholds for Bad Credit (positive class = 1)
# - p < LOW_RISK_MAX          -> Low Estimated Risk     -> Approve Loan (model-based)
# - LOW_RISK_MAX <= p < HIGH  -> Medium Estimated Risk  -> Review Manually
# - p >= HIGH_RISK_MIN        -> High Estimated Risk    -> Reject Application (model-based)
DEFAULT_LOW_RISK_MAX: float = 0.30
DEFAULT_HIGH_RISK_MIN: float = 0.55

# Bounds for user-adjustable threshold controls
THRESHOLD_MIN: float = 0.05
THRESHOLD_MAX: float = 0.95
THRESHOLD_STEP: float = 0.05

# Color palette — Professional Navy, White, Blue & Cyan Banking Analytics Theme
PALETTE = {
    "bg_primary": "#08101E",
    "bg_card": "#0F1B30",
    "bg_card_alt": "#14233C",
    "border": "#1E3354",
    "text_primary": "#F8FAFC",
    "text_secondary": "#CBD5E1",
    "text_muted": "#94A3B8",
    "blue": "#2563EB",
    "blue_light": "#3B82F6",
    "cyan": "#06B6D4",
    "cyan_light": "#22D3EE",
    "good": "#10B981",
    "medium": "#F59E0B",
    "high": "#EF4444",
}

EDUCATIONAL_DISCLAIMER: str = (
    "Educational Estimate Only: Risk probabilities and loan recommendations are produced by "
    "an educational machine learning model trained on the historical UCI Statlog German Credit "
    "dataset (1,000 records, ID 144). They are not financial advice, regulatory credit scores, "
    "or actual bank lending decisions."
)


@dataclass(frozen=True)
class RiskThresholds:
    """Validated probability cutoffs separating Low, Medium, and High estimated risk."""

    low_risk_max: float = DEFAULT_LOW_RISK_MAX
    high_risk_min: float = DEFAULT_HIGH_RISK_MIN

    def __post_init__(self) -> None:
        if not (0.0 < self.low_risk_max < self.high_risk_min < 1.0):
            raise ValueError(
                f"Invalid thresholds: expected 0 < low_risk_max ({self.low_risk_max}) "
                f"< high_risk_min ({self.high_risk_min}) < 1."
            )
