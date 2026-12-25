"""Reusable, leakage-free Scikit-learn preprocessing pipeline and stratified splitting."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def build_preprocessor(
    numerical_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer handling missing values, encoding, and optional scaling.

    - Numerical pipeline: median imputation + optional StandardScaler (recommended for
      linear models such as Logistic Regression; optional for tree-based models).
    - Categorical pipeline: most-frequent imputation + OneHotEncoder(handle_unknown='ignore').

    Fitting occurs strictly inside a Scikit-learn Pipeline on training folds only to
    prevent data leakage.
    """
    num_cols = list(numerical_features) if numerical_features is not None else list(NUMERICAL_FEATURES)
    cat_cols = list(categorical_features) if categorical_features is not None else list(CATEGORICAL_FEATURES)

    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=numeric_steps), num_cols),
            ("cat", Pipeline(steps=categorical_steps), cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return preprocessor


def split_stratified(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a reproducible stratified train-test split preserving class proportions."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract clean, human-readable transformed feature names from a fitted ColumnTransformer."""
    raw_names = preprocessor.get_feature_names_out().tolist()
    cleaned: list[str] = []
    for name in raw_names:
        cleaned.append(name.replace("num__", "").replace("cat__", ""))
    return cleaned
