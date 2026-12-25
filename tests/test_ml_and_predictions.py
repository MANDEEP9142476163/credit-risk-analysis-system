"""QA tests for model training, persistence, inference, validation, and recommendations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.config import DEFAULT_HIGH_RISK_MIN, DEFAULT_LOW_RISK_MAX, RiskThresholds
from src.data_loader import load_german_credit_raw, prepare_features_and_target
from src.features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from src.predict import classify_risk_tier, load_model_bundle, predict_batch, predict_single
from src.recommendations import build_recommendation, get_risk_bucket, identify_customer_risk_signals
from src.train import train_and_evaluate


def test_saved_model_bundle_loads_and_matches_metadata():
    pipeline, meta, finfo = load_model_bundle()
    assert list(pipeline.named_steps.keys()) == ["preprocessor", "classifier"]
    assert meta["model_name"] in {"Logistic Regression", "Decision Tree", "Random Forest"}
    assert finfo["all_features"] == ALL_FEATURES
    assert finfo["target"]["positive_class"] == 1
    assert 0.5 < meta["test_metrics"]["roc_auc"] <= 1.0
    assert 0.5 < meta["cv_metrics"]["roc_auc_mean"] <= 1.0


def test_missing_model_files_raise_clear_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Run `python -m src.train`"):
        load_model_bundle(tmp_path)


def test_train_and_evaluate_pipeline_isolated_tmp_dir(tmp_path: Path):
    raw_df, _ = load_german_credit_raw()
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    result = train_and_evaluate(
        raw_df=raw_df,
        models_dir=models_dir,
        reports_dir=reports_dir,
        random_state=42,
        test_size=0.2,
        cv_folds=3,
    )
    assert Path(result["model_path"]).exists()
    assert Path(result["metadata_path"]).exists()
    assert Path(result["feature_info_path"]).exists()
    assert Path(result["comparison_csv_path"]).exists()
    assert Path(result["eval_json_path"]).exists()
    assert Path(result["classification_reports_path"]).exists()
    assert len(result["comparison_table"]) == 3


def test_predict_single_and_batch_probability_consistency():
    raw_df, _ = load_german_credit_raw()
    X, _, _ = prepare_features_and_target(raw_df)
    pipeline, _, _ = load_model_bundle()

    sample = X.head(15)
    batch = predict_batch(sample, threshold=0.50)
    direct = pipeline.predict_proba(sample[ALL_FEATURES])[:, 1]

    assert np.allclose(batch["bad_credit_probability"].values, np.round(direct, 4))
    assert np.allclose(batch["bad_credit_probability"] + batch["good_credit_probability"], 1.0, atol=1e-4)
    assert set(batch["predicted_class"].unique()).issubset({0, 1})

    single = predict_single(sample.iloc[0].to_dict(), threshold=0.50)
    assert single["bad_credit_probability"] == float(batch.iloc[0]["bad_credit_probability"])
    assert pytest.approx(single["bad_credit_probability"] + single["good_credit_probability"], abs=1e-4) == 1.0


def test_predict_handles_unseen_category_and_missing_values():
    raw_df, _ = load_german_credit_raw()
    X, _, _ = prepare_features_and_target(raw_df)
    record = X.iloc[0].to_dict()
    record[CATEGORICAL_FEATURES[0]] = "UNSEEN_CODE"
    record[NUMERICAL_FEATURES[0]] = np.nan

    res = predict_single(record, threshold=0.50)
    assert 0.0 <= res["bad_credit_probability"] <= 1.0
    assert res["predicted_class"] in (0, 1)


@pytest.mark.parametrize("bad_threshold", [-0.1, 0.0, 1.0, 1.5])
def test_predict_rejects_invalid_thresholds(bad_threshold: float):
    raw_df, _ = load_german_credit_raw()
    X, _, _ = prepare_features_and_target(raw_df)
    with pytest.raises(ValueError, match="Threshold must be between 0 and 1"):
        predict_single(X.iloc[0].to_dict(), threshold=bad_threshold)
    with pytest.raises(ValueError, match="Threshold must be between 0 and 1"):
        predict_batch(X.head(3), threshold=bad_threshold)


def test_predict_rejects_missing_features():
    with pytest.raises(ValueError, match="missing required features"):
        predict_single({"age_years": 30}, threshold=0.50)


def test_risk_thresholds_validation_and_boundaries():
    with pytest.raises(ValueError, match="Invalid thresholds"):
        RiskThresholds(low_risk_max=0.60, high_risk_min=0.40)
    with pytest.raises(ValueError, match="Invalid thresholds"):
        RiskThresholds(low_risk_max=0.50, high_risk_min=0.50)
    with pytest.raises(ValueError, match="Invalid thresholds"):
        RiskThresholds(low_risk_max=0.0, high_risk_min=0.50)

    th = RiskThresholds(DEFAULT_LOW_RISK_MAX, DEFAULT_HIGH_RISK_MIN)
    assert get_risk_bucket(0.0, th)["decision"] == "Approve Loan"
    assert get_risk_bucket(0.2999, th)["decision"] == "Approve Loan"
    assert get_risk_bucket(0.30, th)["decision"] == "Review Manually"
    assert get_risk_bucket(0.5499, th)["decision"] == "Review Manually"
    assert get_risk_bucket(0.55, th)["decision"] == "Reject Application"
    assert get_risk_bucket(1.0, th)["decision"] == "Reject Application"


def test_classify_risk_tier_and_recommendation_payload():
    assert classify_risk_tier(0.10) == "Low Risk"
    assert classify_risk_tier(0.35) == "Moderate Risk"
    assert classify_risk_tier(0.60) == "High Risk"
    assert classify_risk_tier(0.85) == "Critical Risk"

    raw_df, _ = load_german_credit_raw()
    X, _, _ = prepare_features_and_target(raw_df)
    _, _, finfo = load_model_bundle()
    c = X.iloc[1].to_dict()
    p = predict_single(c, threshold=DEFAULT_HIGH_RISK_MIN)
    rec = build_recommendation(c, p, RiskThresholds(), finfo["numeric_stats"])

    assert "decision_label" in rec
    assert "disclaimer" in rec
    assert "Educational Estimate Only" in rec["disclaimer"]
    assert isinstance(rec["risk_flags"], list)
    assert isinstance(rec["strengths"], list)

    signals = identify_customer_risk_signals(c, finfo["numeric_stats"])
    assert isinstance(signals["risk_flags"], list)
    assert isinstance(signals["strengths"], list)
