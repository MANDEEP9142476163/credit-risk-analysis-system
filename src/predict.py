"""Reusable inference module for loading the saved Credit Risk pipeline and scoring customers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features import ALL_FEATURES, TARGET_LABELS

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def load_model_bundle(models_dir: Path | str = DEFAULT_MODELS_DIR) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load the persisted Joblib pipeline, model metadata, and feature information."""
    models_dir = Path(models_dir)
    model_path = models_dir / "credit_risk_model.joblib"
    metadata_path = models_dir / "model_metadata.json"
    feature_info_path = models_dir / "feature_info.json"

    for path in (model_path, metadata_path, feature_info_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required model artifact not found: {path}. "
                "Run `python -m src.train` to train and save the model pipeline."
            )

    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    feature_info = json.loads(feature_info_path.read_text(encoding="utf-8"))
    return pipeline, metadata, feature_info


def classify_risk_tier(bad_credit_probability: float) -> str:
    """Map predicted Bad Credit probability (0–1) to a banking risk tier."""
    if bad_credit_probability < 0.25:
        return "Low Risk"
    if bad_credit_probability < 0.50:
        return "Moderate Risk"
    if bad_credit_probability < 0.70:
        return "High Risk"
    return "Critical Risk"


def predict_single(
    customer_data: dict[str, Any],
    threshold: float = 0.50,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """Predict credit risk probability and label for a single customer record."""
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Threshold must be between 0 and 1 (exclusive), got {threshold}.")

    missing = [col for col in ALL_FEATURES if col not in customer_data]
    if missing:
        raise ValueError(f"Customer input is missing required features: {missing}")

    pipeline, metadata, _ = load_model_bundle(models_dir)
    df = pd.DataFrame([{col: customer_data[col] for col in ALL_FEATURES}])
    proba_bad = float(pipeline.predict_proba(df)[0, 1])
    pred_class = int(proba_bad >= threshold)

    return {
        "model_name": metadata.get("model_name", "Unknown"),
        "bad_credit_probability": round(proba_bad, 4),
        "good_credit_probability": round(1.0 - proba_bad, 4),
        "predicted_class": pred_class,
        "risk_label": TARGET_LABELS[pred_class],
        "risk_tier": classify_risk_tier(proba_bad),
        "threshold_used": threshold,
    }


def predict_batch(
    df: pd.DataFrame,
    threshold: float = 0.50,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
) -> pd.DataFrame:
    """Score a DataFrame of customer records and append probability and risk label columns."""
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Threshold must be between 0 and 1 (exclusive), got {threshold}.")

    missing = [col for col in ALL_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required features: {missing}")

    pipeline, _, _ = load_model_bundle(models_dir)
    proba_bad = pipeline.predict_proba(df[ALL_FEATURES])[:, 1]
    preds = (proba_bad >= threshold).astype(int)

    out = df.copy()
    out["bad_credit_probability"] = proba_bad.round(4)
    out["good_credit_probability"] = (1.0 - proba_bad).round(4)
    out["predicted_class"] = preds
    out["risk_label"] = [TARGET_LABELS[int(c)] for c in preds]
    out["risk_tier"] = [classify_risk_tier(float(p)) for p in proba_bad]
    return out
