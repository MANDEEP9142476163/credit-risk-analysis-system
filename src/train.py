"""Model training, cross-validation, evaluation, visualization, and persistence pipeline.

Compares three classification pipelines on the UCI Statlog (German Credit) dataset:
    1. Logistic Regression (with StandardScaler + OneHotEncoder)
    2. Decision Tree Classifier (with OneHotEncoder, unscaled numeric)
    3. Random Forest Classifier (with OneHotEncoder, unscaled numeric)

Key guarantees:
    - Stratified 80/20 train-test split with fixed random_state (test set strictly isolated).
    - Preprocessing fitted exclusively inside each Scikit-learn Pipeline.
    - Class imbalance (70% Good / 30% Bad) handled inside estimators via class_weight='balanced'.
    - Best model selected strictly by 5-fold Stratified CV ROC-AUC on training data only
      (tie-broken by CV F1-score) to avoid peeking at the held-out test set.
    - Positive class (1) explicitly corresponds to Bad Credit (High Risk).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import inspect_dataset, load_german_credit_raw, prepare_features_and_target
from src.features import (
    ALL_FEATURES,
    CATEGORY_CODE_LABELS,
    CATEGORICAL_FEATURES,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    FEATURE_DISPLAY_NAMES,
    NUMERICAL_FEATURES,
    RAW_TARGET_COL,
    RAW_TO_CLEAN_COLUMNS,
    TARGET_COL,
    TARGET_LABELS,
    TARGET_MAPPING,
)
from src.preprocessing import build_preprocessor, get_transformed_feature_names, split_stratified

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_EVAL_PLOTS_DIR = DEFAULT_REPORTS_DIR / "evaluation"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5
DEFAULT_THRESHOLD: float = 0.50

# Theme colors aligned with EDA charts
BG_DARK = "#0B1220"
PANEL_DARK = "#111C33"
GRID_COLOR = "#223254"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
MODEL_COLORS = {
    "Logistic Regression": "#06B6D4",
    "Decision Tree": "#F59E0B",
    "Random Forest": "#3B82F6",
}


def _apply_plot_theme() -> None:
    sns.set_theme(style="darkgrid")
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": PANEL_DARK,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "text.color": TEXT_PRIMARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.55,
            "legend.facecolor": PANEL_DARK,
            "legend.edgecolor": GRID_COLOR,
            "legend.labelcolor": TEXT_PRIMARY,
            "savefig.facecolor": BG_DARK,
            "savefig.edgecolor": BG_DARK,
            "font.family": "DejaVu Sans",
            "font.size": 10,
        }
    )


def build_candidate_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Construct complete preprocessing + estimator pipelines for model comparison."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        alpha=1.0,
                        class_weight="balanced",
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=6,
                        min_samples_split=20,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_split=10,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def _extract_feature_importance(pipeline: Pipeline, top_n: int = 15) -> list[dict[str, Any]]:
    """Extract top feature importances or absolute logistic coefficients from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    names = get_transformed_feature_names(preprocessor)

    if hasattr(clf, "feature_importances_"):
        raw_vals = np.asarray(clf.feature_importances_, dtype=float)
        kind = "gini_importance"
        signed_vals = raw_vals
    elif hasattr(clf, "coef_"):
        signed_vals = np.asarray(clf.coef_[0], dtype=float)
        raw_vals = np.abs(signed_vals)
        kind = "abs_coefficient"
    else:
        return []

    order = np.argsort(raw_vals)[::-1][:top_n]
    return [
        {
            "feature": names[i],
            "importance": round(float(raw_vals[i]), 5),
            "signed_value": round(float(signed_vals[i]), 5),
            "type": kind,
        }
        for i in order
    ]


def _compute_uci_cost(cm: np.ndarray) -> int:
    """Compute official UCI Statlog misclassification cost: FP*1 + FN*5."""
    tn, fp, fn, tp = cm.ravel()
    return int(fp * COST_FALSE_POSITIVE + fn * COST_FALSE_NEGATIVE)


def _save_evaluation_charts(
    results: dict[str, dict[str, Any]],
    selected_model_name: str,
    out_dir: Path,
) -> dict[str, str]:
    """Generate ROC curve, confusion matrix, metric comparison, and feature importance charts."""
    _apply_plot_theme()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    # 1. Combined ROC Curves
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for name, res in results.items():
        auc_val = res["test_metrics"]["roc_auc"]
        lw = 2.6 if name == selected_model_name else 1.9
        suffix = " ★" if name == selected_model_name else ""
        ax.plot(
            res["roc_curve"]["fpr"],
            res["roc_curve"]["tpr"],
            color=MODEL_COLORS.get(name, "#94A3B8"),
            linewidth=lw,
            label=f"{name}{suffix} (AUC = {auc_val:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.3, label="Random Baseline (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (Good flagged as Bad)")
    ax.set_ylabel("True Positive Rate / Recall (Bad caught)")
    ax.set_title("ROC Curves — Held-Out Test Set (Positive = Bad Credit)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    roc_path = out_dir / "roc_curves.png"
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["roc_curves"] = str(roc_path)

    # 2. Confusion Matrices Side-by-Side
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.6))
    for ax, (name, res) in zip(axes, results.items()):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Good (0)", "Pred Bad (1)"],
            yticklabels=["Actual Good (0)", "Actual Bad (1)"],
            linewidths=1.0,
            linecolor=BG_DARK,
            annot_kws={"size": 13, "weight": "bold"},
            ax=ax,
        )
        star = " ★" if name == selected_model_name else ""
        cost = res["test_metrics"]["uci_cost_score"]
        ax.set_title(f"{name}{star}\n(UCI Cost = {cost})", fontsize=11.5, fontweight="bold", pad=10)
    fig.suptitle("Confusion Matrices — Held-Out Test Set (n = 200)", fontsize=13.5, fontweight="bold", y=1.03)
    cm_path = out_dir / "confusion_matrices.png"
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["confusion_matrices"] = str(cm_path)

    # 3. Metric Comparison Bar Chart
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision\n(Bad Credit)", "Recall\n(Bad Credit)", "F1-Score\n(Bad Credit)", "ROC-AUC"]
    x = np.arange(len(metric_keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    for idx, (name, res) in enumerate(results.items()):
        vals = [res["test_metrics"][k] for k in metric_keys]
        offset = (idx - (len(results) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width, color=MODEL_COLORS.get(name, "#94A3B8"), label=name)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison — Held-Out Test Set", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(results))
    comp_path = out_dir / "model_metrics_comparison.png"
    fig.tight_layout()
    fig.savefig(comp_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["model_metrics_comparison"] = str(comp_path)

    # 4. Feature Importance for Selected Model
    fi = results[selected_model_name]["top_features"]
    if fi:
        fi_df = pd.DataFrame(fi).iloc[::-1]
        kind = fi_df["type"].iloc[0]
        fig, ax = plt.subplots(figsize=(10.2, 6.2))
        if kind == "abs_coefficient":
            bar_colors = ["#EF4444" if v > 0 else "#10B981" for v in fi_df["signed_value"]]
            ax.barh(fi_df["feature"], fi_df["signed_value"], color=bar_colors)
            ax.axvline(0, color=TEXT_MUTED, linewidth=1.0)
            ax.set_xlabel("Logistic Regression Coefficient (Red ↑ Risk, Green ↓ Risk)")
            title_suffix = "Top Predictive Features (Signed Coefficients)"
        else:
            ax.barh(fi_df["feature"], fi_df["importance"], color=MODEL_COLORS.get(selected_model_name, "#06B6D4"))
            ax.set_xlabel("Importance Score (Gini)")
            title_suffix = "Top Predictive Features (Importance)"
        ax.set_title(f"{selected_model_name} — {title_suffix}", fontsize=12.5, fontweight="bold", pad=12)
        fi_path = out_dir / "feature_importance.png"
        fig.tight_layout()
        fig.savefig(fi_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved["feature_importance"] = str(fi_path)

    return saved


def _build_feature_info(
    X_raw: pd.DataFrame,
    fitted_pipeline: Pipeline,
) -> dict[str, Any]:
    """Build rich feature metadata JSON for UI inputs, validation, and model transparency."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    transformed_names = get_transformed_feature_names(preprocessor)

    numeric_stats: dict[str, dict[str, float | int]] = {}
    for col in NUMERICAL_FEATURES:
        s = X_raw[col]
        numeric_stats[col] = {
            "min": int(s.min()),
            "max": int(s.max()),
            "median": float(s.median()),
            "mean": round(float(s.mean()), 2),
            "p05": float(s.quantile(0.05)),
            "p95": float(s.quantile(0.95)),
        }

    categorical_options: dict[str, list[dict[str, str]]] = {}
    for col in CATEGORICAL_FEATURES:
        codes = sorted(X_raw[col].dropna().unique().tolist())
        labels_map = CATEGORY_CODE_LABELS.get(col, {})
        categorical_options[col] = [
            {"code": str(code), "label": labels_map.get(str(code), str(code))} for code in codes
        ]

    return {
        "all_features": ALL_FEATURES,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "raw_to_clean_columns": RAW_TO_CLEAN_COLUMNS,
        "feature_display_names": FEATURE_DISPLAY_NAMES,
        "category_code_labels": CATEGORY_CODE_LABELS,
        "categorical_options": categorical_options,
        "numeric_stats": numeric_stats,
        "transformed_feature_count": len(transformed_names),
        "transformed_feature_names": transformed_names,
        "target": {
            "raw_column": RAW_TARGET_COL,
            "clean_column": TARGET_COL,
            "mapping_raw_to_binary": {str(k): v for k, v in TARGET_MAPPING.items()},
            "binary_labels": {str(k): v for k, v in TARGET_LABELS.items()},
            "positive_class": 1,
            "positive_class_meaning": "Bad Credit (High Risk)",
        },
    }


def train_and_evaluate(
    raw_df: pd.DataFrame | None = None,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
    cv_folds: int = CV_FOLDS,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Execute the full preprocessing, CV comparison, test evaluation, and saving workflow."""
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    eval_plots_dir = reports_dir / "evaluation"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    eval_plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & inspect raw data
    if raw_df is None:
        raw_df, data_meta = load_german_credit_raw()
    else:
        data_meta = {"source": "provided_dataframe"}

    raw_inspection = inspect_dataset(raw_df)
    X, y, duplicates_removed = prepare_features_and_target(raw_df, drop_duplicates=True)

    # 2. Stratified train-test split (test set isolated from CV & training)
    X_train, X_test, y_train, y_test = split_stratified(X, y, test_size=test_size, random_state=random_state)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }

    candidates = build_candidate_pipelines(random_state=random_state)
    fitted_pipelines: dict[str, Pipeline] = {}
    results: dict[str, dict[str, Any]] = {}
    comparison_rows: list[dict[str, Any]] = []
    report_text_blocks: list[str] = []

    for name, pipeline in candidates.items():
        # Cross-validation strictly on training fold data
        cv_scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

        # Fit pipeline on full training set
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline

        # Evaluate on untouched held-out test set
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        uci_cost = _compute_uci_cost(cm)

        fpr, tpr, _ = roc_curve(y_test, y_proba, pos_label=1)
        clf_report_dict = classification_report(
            y_test,
            y_pred,
            target_names=["Good Credit (0)", "Bad Credit (1)"],
            output_dict=True,
            zero_division=0,
        )
        clf_report_str = classification_report(
            y_test,
            y_pred,
            target_names=["Good Credit (0)", "Bad Credit (1)"],
            digits=4,
            zero_division=0,
        )

        cv_summary = {
            "roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
            "f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            "f1_std": round(float(np.std(cv_scores["test_f1"])), 4),
            "recall_mean": round(float(np.mean(cv_scores["test_recall"])), 4),
            "precision_mean": round(float(np.mean(cv_scores["test_precision"])), 4),
            "accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
        }

        test_metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "uci_cost_score": uci_cost,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }

        results[name] = {
            "cv_metrics": cv_summary,
            "test_metrics": test_metrics,
            "confusion_matrix": cm.tolist(),
            "classification_report": clf_report_dict,
            "roc_curve": {
                "fpr": [round(float(v), 5) for v in fpr],
                "tpr": [round(float(v), 5) for v in tpr],
            },
            "hyperparameters": pipeline.named_steps["classifier"].get_params(),
            "top_features": _extract_feature_importance(pipeline, top_n=15),
        }

        comparison_rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": cv_summary["roc_auc_mean"],
                "cv_roc_auc_std": cv_summary["roc_auc_std"],
                "cv_f1_mean": cv_summary["f1_mean"],
                "test_accuracy": test_metrics["accuracy"],
                "test_precision_bad": test_metrics["precision"],
                "test_recall_bad": test_metrics["recall"],
                "test_f1_bad": test_metrics["f1_score"],
                "test_roc_auc": test_metrics["roc_auc"],
                "uci_cost_score": uci_cost,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )

        report_text_blocks.append(
            f"{'=' * 68}\n"
            f"MODEL: {name}\n"
            f"5-Fold CV ROC-AUC: {cv_summary['roc_auc_mean']:.4f} +/- {cv_summary['roc_auc_std']:.4f} | "
            f"CV F1 (Bad): {cv_summary['f1_mean']:.4f} +/- {cv_summary['f1_std']:.4f}\n"
            f"Test ROC-AUC: {test_metrics['roc_auc']:.4f} | UCI Cost (FP*1 + FN*5): {uci_cost}\n"
            f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm.tolist()}\n"
            f"{'-' * 68}\n"
            f"{clf_report_str}\n"
        )

    # 3. Select best model strictly by 5-fold CV ROC-AUC (tie-break: CV F1) on training data
    best_model_name = max(
        results.keys(),
        key=lambda m: (results[m]["cv_metrics"]["roc_auc_mean"], results[m]["cv_metrics"]["f1_mean"]),
    )
    best_pipeline = fitted_pipelines[best_model_name]

    # 4. Save diagnostic evaluation plots
    plot_paths = _save_evaluation_charts(results, best_model_name, eval_plots_dir)

    # 5. Save complete winning pipeline via Joblib
    model_path = models_dir / "credit_risk_model.joblib"
    joblib.dump(best_pipeline, model_path)

    # Also save model comparison CSV & full evaluation JSON/TXT
    comparison_df = pd.DataFrame(comparison_rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    comparison_csv_path = reports_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)

    # Convert numpy types safely inside hyperparameters
    def _json_safe(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return str(obj)

    evaluation_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "Statlog (German Credit Data)",
            "uci_id": 144,
            "source_meta": data_meta,
            "raw_inspection": raw_inspection,
            "duplicates_removed": duplicates_removed,
            "n_samples_used": int(len(X)),
            "n_features_raw": int(X.shape[1]),
            "positive_class": "1 = Bad Credit (High Risk)",
            "negative_class": "0 = Good Credit (Low Risk)",
            "cost_matrix": {"false_positive_cost": COST_FALSE_POSITIVE, "false_negative_cost": COST_FALSE_NEGATIVE},
        },
        "split": {
            "strategy": "Stratified train-test split",
            "test_size": test_size,
            "random_state": random_state,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "train_bad_rate": round(float(y_train.mean()), 4),
            "test_bad_rate": round(float(y_test.mean()), 4),
            "cv_folds": cv_folds,
        },
        "decision_threshold": threshold,
        "selected_model": best_model_name,
        "selection_criterion": "Highest 5-fold Stratified CV ROC-AUC on training set (tie-broken by CV F1-score); held-out test set untouched during selection.",
        "models": results,
        "evaluation_plots": plot_paths,
    }
    eval_json_path = reports_dir / "model_evaluation.json"
    eval_json_path.write_text(json.dumps(evaluation_payload, indent=2, default=_json_safe), encoding="utf-8")

    clf_reports_path = reports_dir / "classification_reports.txt"
    clf_reports_path.write_text(
        f"CREDIT RISK ANALYSIS SYSTEM — CLASSIFICATION REPORTS\n"
        f"Selected Model: {best_model_name} (by 5-fold CV ROC-AUC)\n"
        f"Decision Threshold: {threshold:.2f} | Positive Class: 1 (Bad Credit / High Risk)\n\n"
        + "\n".join(report_text_blocks),
        encoding="utf-8",
    )

    # 6. Save model metadata & feature info JSON inside models/
    feature_info = _build_feature_info(X, best_pipeline)
    feature_info_path = models_dir / "feature_info.json"
    feature_info_path.write_text(json.dumps(feature_info, indent=2), encoding="utf-8")

    model_metadata = {
        "model_name": best_model_name,
        "model_file": str(model_path.name),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_criterion": evaluation_payload["selection_criterion"],
        "decision_threshold": threshold,
        "random_state": random_state,
        "dataset_uci_id": 144,
        "n_samples_total": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features_raw": int(X.shape[1]),
        "n_features_transformed": feature_info["transformed_feature_count"],
        "class_mapping": {
            "original_1": "0 (Good Credit / Low Risk)",
            "original_2": "1 (Bad Credit / High Risk — positive class)",
        },
        "cv_metrics": results[best_model_name]["cv_metrics"],
        "test_metrics": results[best_model_name]["test_metrics"],
        "confusion_matrix": results[best_model_name]["confusion_matrix"],
        "hyperparameters": results[best_model_name]["hyperparameters"],
        "top_features": results[best_model_name]["top_features"],
        "cost_matrix": {"false_positive_cost": COST_FALSE_POSITIVE, "false_negative_cost": COST_FALSE_NEGATIVE},
    }
    metadata_path = models_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(model_metadata, indent=2, default=_json_safe), encoding="utf-8")

    return {
        "selected_model": best_model_name,
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "feature_info_path": str(feature_info_path),
        "comparison_csv_path": str(comparison_csv_path),
        "eval_json_path": str(eval_json_path),
        "classification_reports_path": str(clf_reports_path),
        "evaluation_plots": plot_paths,
        "comparison_table": comparison_rows,
        "model_metadata": model_metadata,
    }


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Selected Model: {summary['selected_model']}")
    print(f"Saved Pipeline: {summary['model_path']}")
    print("\nModel Comparison:")
    print(pd.DataFrame(summary["comparison_table"]).to_string(index=False))
