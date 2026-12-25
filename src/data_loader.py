"""Data loading, caching, validation, and inspection utilities for UCI German Credit data."""

from __future__ import annotations

import json
import ssl
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.features import (
    ALL_FEATURES,
    RAW_TARGET_COL,
    RAW_TO_CLEAN_COLUMNS,
    TARGET_COL,
    TARGET_MAPPING,
    TARGET_SHORT_LABELS,
)

UCI_DATASET_ID: int = 144
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_RAW_CSV = DEFAULT_DATA_DIR / "german_credit_raw.csv"
DEFAULT_METADATA_JSON = DEFAULT_DATA_DIR / "dataset_metadata.json"


class DatasetLoadError(RuntimeError):
    """Raised when the German Credit dataset cannot be fetched or validated."""


@contextmanager
def _system_ca_ssl_context():
    """Temporarily fall back to the OS default SSL trust store (keeps TLS verification enabled).

    `ucimlrepo 0.0.7` hardcodes `cafile=certifi.where()` into `ssl.create_default_context`.
    On Windows machines where the root CA resides in the system certificate store rather than
    certifi's bundle, stripping only the `cafile` override uses the OS trust store while
    retaining full certificate verification.
    """
    orig_factory = ssl.create_default_context

    def _patched(*args: Any, **kwargs: Any) -> ssl.SSLContext:
        kwargs.pop("cafile", None)
        return orig_factory(*args, **kwargs)

    ssl.create_default_context = _patched
    try:
        yield
    finally:
        ssl.create_default_context = orig_factory


def _fetch_from_uci(dataset_id: int = UCI_DATASET_ID) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch the UCI dataset using ucimlrepo, with system-CA SSL fallback on cert error."""
    from ucimlrepo import fetch_ucirepo

    last_error: Exception | None = None
    for use_system_ca in (False, True):
        try:
            if use_system_ca:
                with _system_ca_ssl_context():
                    dataset = fetch_ucirepo(id=dataset_id)
            else:
                dataset = fetch_ucirepo(id=dataset_id)

            raw_df = dataset.data.original.copy()
            meta = {
                "name": dataset.metadata.name,
                "uci_id": dataset.metadata.uci_id,
                "num_instances": int(dataset.metadata.num_instances),
                "num_features": int(dataset.metadata.num_features),
                "has_missing_values": str(dataset.metadata.has_missing_values),
                "data_url": str(dataset.metadata.data_url),
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "ssl_mode": "system_ca_store" if use_system_ca else "certifi",
                "source": "ucimlrepo",
            }
            return raw_df, meta
        except Exception as exc:
            last_error = exc

    raise DatasetLoadError(
        f"Failed to download UCI Statlog German Credit dataset (ID {dataset_id}): {last_error}. "
        "Please verify your internet connection or upload the official CSV manually."
    ) from last_error


def load_german_credit_raw(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw German Credit dataset from local cache or fetch from UCI repository.

    Never silently substitutes synthetic data. Raises DatasetLoadError on failure.
    """
    data_dir = Path(data_dir)
    raw_csv = data_dir / DEFAULT_RAW_CSV.name
    meta_json = data_dir / DEFAULT_METADATA_JSON.name

    if raw_csv.exists() and not force_refresh:
        df = pd.read_csv(raw_csv)
        meta: dict[str, Any] = {"source": "local_cache", "cache_path": str(raw_csv)}
        if meta_json.exists():
            try:
                stored = json.loads(meta_json.read_text(encoding="utf-8"))
                meta = {**stored, "loaded_from": "local_cache", "cache_path": str(raw_csv)}
            except json.JSONDecodeError:
                pass
        return df, meta

    df, meta = _fetch_from_uci(UCI_DATASET_ID)
    data_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_csv, index=False)
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["loaded_from"] = "uci_live"
    meta["cache_path"] = str(raw_csv)
    return df, meta


def load_uploaded_csv(file_obj: Any) -> pd.DataFrame:
    """Load and minimally validate a user-uploaded German Credit CSV file."""
    try:
        df = pd.read_csv(file_obj)
    except Exception as exc:
        raise DatasetLoadError(f"Could not parse uploaded CSV file: {exc}") from exc

    if df.empty:
        raise DatasetLoadError("The uploaded CSV file is empty.")

    raw_cols_ok = set(RAW_TO_CLEAN_COLUMNS.keys()).issubset(df.columns)
    clean_cols_ok = (set(ALL_FEATURES) | {TARGET_COL}).issubset(df.columns)
    if not (raw_cols_ok or clean_cols_ok):
        missing_raw = sorted(set(RAW_TO_CLEAN_COLUMNS.keys()) - set(df.columns))
        raise DatasetLoadError(
            "Uploaded CSV is missing required German Credit columns. "
            f"Expected raw UCI columns (Attribute1..Attribute20, class) or clean schema. "
            f"Missing raw columns: {missing_raw}"
        )
    return df


def standardize_dataframe(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Rename raw UCI columns to canonical clean names and map target labels to {0, 1}.

    Target mapping (verified against UCI ID 144 metadata):
        Original 1 (Good Credit) -> 0 (Low Risk / negative class)
        Original 2 (Bad Credit)  -> 1 (High Risk / positive class)
    """
    out = df.copy()
    rename_map = {k: v for k, v in RAW_TO_CLEAN_COLUMNS.items() if k in out.columns}
    if rename_map:
        out = out.rename(columns=rename_map)

    missing_features = [col for col in ALL_FEATURES if col not in out.columns]
    if missing_features:
        raise DatasetLoadError(f"Dataset is missing required feature columns: {missing_features}")

    if require_target:
        if TARGET_COL not in out.columns:
            raise DatasetLoadError(
                f"Dataset is missing target column ('{RAW_TARGET_COL}' or '{TARGET_COL}')."
            )
        unique_vals = set(out[TARGET_COL].dropna().unique().tolist())
        if unique_vals.issubset({1, 2}):
            out[TARGET_COL] = out[TARGET_COL].map(TARGET_MAPPING).astype("Int64")
        elif unique_vals.issubset({0, 1}):
            out[TARGET_COL] = out[TARGET_COL].astype("Int64")
        else:
            raise DatasetLoadError(
                f"Unexpected target values found in '{TARGET_COL}': {sorted(unique_vals)}. "
                "Expected UCI labels {1: Good, 2: Bad} or already-mapped binary {0: Good, 1: Bad}."
            )

    return out


def prepare_features_and_target(
    raw_df: pd.DataFrame,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Standardize schema, optionally remove exact duplicates, and split into (X, y).

    Returns:
        X: Feature DataFrame with canonical column ordering (ALL_FEATURES).
        y: Binary target Series (0 = Good Credit, 1 = Bad Credit / High Risk).
        duplicates_removed: Number of duplicate rows dropped.
    """
    df = standardize_dataframe(raw_df, require_target=True)
    duplicates_removed = int(df.duplicated().sum())
    if drop_duplicates and duplicates_removed > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    if df[TARGET_COL].isna().any():
        df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()
    return X, y, duplicates_removed


def inspect_dataset(df: pd.DataFrame, target_col: str | None = None) -> dict[str, Any]:
    """Compute real structural and quality statistics for a dataset DataFrame."""
    missing_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    dtypes_by_col = {col: str(dtype) for col, dtype in df.dtypes.items()}

    report: dict[str, Any] = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_values": int(df.isna().sum().sum()),
        "missing_by_column": missing_by_col,
        "columns_with_missing": {k: v for k, v in missing_by_col.items() if v > 0},
        "dtypes": dtypes_by_col,
    }

    inferred_target = target_col
    if inferred_target is None:
        if TARGET_COL in df.columns:
            inferred_target = TARGET_COL
        elif RAW_TARGET_COL in df.columns:
            inferred_target = RAW_TARGET_COL

    if inferred_target and inferred_target in df.columns:
        counts = df[inferred_target].value_counts(dropna=False).sort_index()
        total = max(len(df), 1)
        dist: dict[str, dict[str, Any]] = {}
        for k, v in counts.items():
            label = str(k)
            if inferred_target == TARGET_COL and k in TARGET_SHORT_LABELS:
                label = f"{k} ({TARGET_SHORT_LABELS[int(k)]})"
            elif inferred_target == RAW_TARGET_COL and k in {1, 2}:
                label = f"{k} ({'Good Credit' if int(k) == 1 else 'Bad Credit'})"
            dist[label] = {"count": int(v), "percentage": round(float(v) / total * 100, 2)}
        report["target_column"] = inferred_target
        report["target_distribution"] = dist

    return report
