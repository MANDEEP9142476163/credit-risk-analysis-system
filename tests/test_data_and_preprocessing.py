"""QA tests for dataset loading, CSV upload, validation, target mapping, and preprocessing."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    DatasetLoadError,
    inspect_dataset,
    load_german_credit_raw,
    load_uploaded_csv,
    prepare_features_and_target,
    standardize_dataframe,
)
from src.features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERICAL_FEATURES, TARGET_COL
from src.preprocessing import build_preprocessor, get_transformed_feature_names, split_stratified


def test_load_cached_dataset_schema_and_target_mapping():
    df, meta = load_german_credit_raw()
    assert df.shape == (1000, 21)
    assert "class" in df.columns
    assert set(df["class"].unique()) == {1, 2}
    assert meta.get("loaded_from") in {"local_cache", "uci_live"}

    X, y, dups = prepare_features_and_target(df, drop_duplicates=True)
    assert dups == 0
    assert list(X.columns) == ALL_FEATURES
    assert X.shape == (1000, 20)
    assert int((y == 0).sum()) == 700  # Good Credit (original 1 -> 0)
    assert int((y == 1).sum()) == 300  # Bad Credit  (original 2 -> 1)


def test_dataset_load_failure_raises_without_synthetic_fallback(tmp_path: Path):
    with patch("src.data_loader._fetch_from_uci", side_effect=DatasetLoadError("network down")):
        with pytest.raises(DatasetLoadError, match="network down"):
            load_german_credit_raw(data_dir=tmp_path, force_refresh=False)
    # Confirm no fake CSV was silently written
    assert not (tmp_path / "german_credit_raw.csv").exists()


def test_inspect_dataset_reports_missing_and_duplicates():
    raw_df, _ = load_german_credit_raw()
    sample = raw_df.head(5).copy()
    sample = pd.concat([sample, sample.iloc[[0]]], ignore_index=True)
    sample.loc[1, "Attribute2"] = np.nan
    sample.loc[2, "Attribute1"] = np.nan

    report = inspect_dataset(sample)
    assert report["n_rows"] == 6
    assert report["duplicate_rows"] == 1
    assert report["total_missing_values"] == 2
    assert report["columns_with_missing"] == {"Attribute1": 1, "Attribute2": 1}


def test_upload_csv_raw_and_clean_schemas():
    raw_df, _ = load_german_credit_raw()
    # Raw UCI schema
    raw_buf = io.BytesIO(raw_df.head(10).to_csv(index=False).encode("utf-8"))
    parsed_raw = load_uploaded_csv(raw_buf)
    assert parsed_raw.shape == (10, 21)

    # Clean schema
    clean_df = standardize_dataframe(raw_df.head(10), require_target=True)
    clean_buf = io.BytesIO(clean_df.to_csv(index=False).encode("utf-8"))
    parsed_clean = load_uploaded_csv(clean_buf)
    assert parsed_clean.shape == (10, 21)


@pytest.mark.parametrize(
    "csv_content,match_text",
    [
        ("", "Could not parse|empty"),
        ("col_a,col_b\n1,2\n", "missing required"),
        ("Attribute1,Attribute2\nA11,12\n", "missing required"),
    ],
)
def test_upload_csv_rejects_invalid_files(csv_content: str, match_text: str):
    buf = io.BytesIO(csv_content.encode("utf-8"))
    with pytest.raises(DatasetLoadError, match=match_text):
        load_uploaded_csv(buf)


def test_standardize_rejects_unexpected_target_labels():
    raw_df, _ = load_german_credit_raw()
    bad = raw_df.head(5).copy()
    bad.loc[0, "class"] = 99
    with pytest.raises(DatasetLoadError, match="Unexpected target values"):
        standardize_dataframe(bad, require_target=True)


def test_prepare_drops_duplicates_and_missing_target():
    raw_df, _ = load_german_credit_raw()
    sample = raw_df.head(4).copy()
    sample = pd.concat([sample, sample.iloc[[0]]], ignore_index=True)
    sample.loc[2, "class"] = np.nan

    X, y, dups = prepare_features_and_target(sample, drop_duplicates=True)
    assert dups == 1
    assert len(X) == 3
    assert len(y) == 3
    assert not y.isna().any()


def test_preprocessor_handles_missing_and_unseen_categories():
    raw_df, _ = load_german_credit_raw()
    X, y, _ = prepare_features_and_target(raw_df)
    X_train, X_test, y_train, y_test = split_stratified(X, y, test_size=0.2, random_state=42)

    # Inject NaNs and an unseen category into a copy of test data
    X_dirty = X_test.head(5).copy()
    X_dirty.iloc[0, X_dirty.columns.get_loc(NUMERICAL_FEATURES[0])] = np.nan
    X_dirty.iloc[1, X_dirty.columns.get_loc(CATEGORICAL_FEATURES[0])] = np.nan
    X_dirty.iloc[2, X_dirty.columns.get_loc(CATEGORICAL_FEATURES[2])] = "A999_UNKNOWN"

    pre = build_preprocessor(scale_numeric=True)
    X_tr_enc = pre.fit_transform(X_train)
    X_dirty_enc = pre.transform(X_dirty)

    assert not np.isnan(X_tr_enc).any()
    assert not np.isnan(X_dirty_enc).any()
    assert X_tr_enc.shape[1] == X_dirty_enc.shape[1]
    assert len(get_transformed_feature_names(pre)) == X_tr_enc.shape[1]

    # Verify numerical features are scaled (~mean 0, std 1) on training set
    num_slice = X_tr_enc[:, : len(NUMERICAL_FEATURES)]
    assert np.allclose(num_slice.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(num_slice.std(axis=0), 1.0, atol=1e-6)


def test_stratified_split_is_disjoint_and_preserves_ratio():
    raw_df, _ = load_german_credit_raw()
    X, y, _ = prepare_features_and_target(raw_df)
    X_train, X_test, y_train, y_test = split_stratified(X, y, test_size=0.2, random_state=42)

    assert len(X_train) == 800
    assert len(X_test) == 200
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert pytest.approx(y_train.mean(), abs=1e-6) == 0.30
    assert pytest.approx(y_test.mean(), abs=1e-6) == 0.30
