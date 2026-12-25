"""Exploratory Data Analysis (EDA) chart generator for the UCI German Credit dataset.

Generates publication-quality charts in `reports/eda/` using a dark-navy banking analytics
palette and exports verified summary statistics to `reports/eda/eda_summary.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import load_german_credit_raw, standardize_dataframe
from src.features import (
    CATEGORY_DISPLAY_ORDER,
    FEATURE_DISPLAY_NAMES,
    NUMERICAL_FEATURES,
    TARGET_COL,
    TARGET_SHORT_LABELS,
    decode_categorical_columns,
)

# Dark-navy banking analytics theme palette
BG_DARK = "#0B1220"
PANEL_DARK = "#111C33"
GRID_COLOR = "#223254"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACCENT_BLUE = "#3B82F6"
ACCENT_CYAN = "#06B6D4"
COLOR_GOOD = "#10B981"   # Good Credit (Low Risk = 0)
COLOR_BAD = "#EF4444"    # Bad Credit (High Risk = 1)
COLOR_AMBER = "#F59E0B"

DEFAULT_EDA_DIR = Path(__file__).resolve().parent.parent / "reports" / "eda"


def _apply_theme() -> None:
    """Configure consistent Matplotlib/Seaborn styling for dark banking analytics charts."""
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


def _save_fig(fig: plt.Figure, out_path: Path) -> str:
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _group_risk_table(df: pd.DataFrame, col: str, order: list[str] | None = None) -> pd.DataFrame:
    grouped = (
        df.groupby(col, observed=False)[TARGET_COL]
        .agg(total="count", bad_count="sum", bad_rate="mean")
        .reset_index()
    )
    grouped["good_count"] = grouped["total"] - grouped["bad_count"]
    grouped["bad_rate_pct"] = grouped["bad_rate"] * 100.0
    if order is not None:
        ordered_vals = [v for v in order if v in grouped[col].values]
        remaining = [v for v in grouped[col].values if v not in ordered_vals]
        cat_type = pd.CategoricalDtype(categories=ordered_vals + remaining, ordered=True)
        grouped[col] = grouped[col].astype(cat_type)
        grouped = grouped.sort_values(col).reset_index(drop=True)
    else:
        grouped = grouped.sort_values("bad_rate_pct", ascending=True).reset_index(drop=True)
    return grouped


def generate_eda_reports(
    raw_df: pd.DataFrame | None = None,
    output_dir: Path | str = DEFAULT_EDA_DIR,
) -> dict[str, Any]:
    """Generate all required EDA visualizations and a JSON statistics summary."""
    _apply_theme()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if raw_df is None:
        raw_df, _ = load_german_credit_raw()

    clean_df = standardize_dataframe(raw_df, require_target=True)
    df = decode_categorical_columns(clean_df)
    overall_bad_rate = float(df[TARGET_COL].mean() * 100.0)
    saved_charts: dict[str, str] = {}

    # 1. Good vs Bad Credit Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = [TARGET_SHORT_LABELS[int(i)] for i in counts.index]
    colors = [COLOR_GOOD if int(i) == 0 else COLOR_BAD for i in counts.index]

    bars = axes[0].bar(labels, counts.values, color=colors, width=0.58, edgecolor="#1E293B", linewidth=1.2)
    axes[0].set_title("Customer Count by Credit Risk Class", fontsize=12, fontweight="bold", pad=12)
    axes[0].set_ylabel("Number of Customers")
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100.0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 14,
            f"{val:,} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
    axes[0].set_ylim(0, max(counts.values) * 1.18)

    wedges, texts, autotexts = axes[1].pie(
        counts.values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops={"width": 0.42, "edgecolor": BG_DARK, "linewidth": 2},
        textprops={"color": TEXT_PRIMARY, "fontsize": 10},
    )
    for t in autotexts:
        t.set_fontweight("bold")
    axes[1].set_title("Class Balance (Positive = Bad Credit)", fontsize=12, fontweight="bold", pad=12)
    fig.suptitle("UCI German Credit Dataset — Good vs. Bad Credit Distribution", fontsize=14, fontweight="bold", y=1.02)
    saved_charts["credit_risk_distribution"] = _save_fig(fig, out_dir / "01_credit_risk_distribution.png")

    # 2. Age Distribution by Credit Risk
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for cls, color in [(0, COLOR_GOOD), (1, COLOR_BAD)]:
        subset = df.loc[df[TARGET_COL] == cls, "age_years"]
        sns.histplot(
            subset,
            bins=18,
            kde=True,
            stat="density",
            color=color,
            alpha=0.40,
            label=f"{TARGET_SHORT_LABELS[cls]} (mean {subset.mean():.1f}y)",
            ax=axes[0],
        )
    axes[0].set_title("Age Distribution Density by Risk Class", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Age (Years)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    sns.boxplot(
        data=df,
        x="credit_risk_label",
        y="age_years",
        hue="credit_risk_label",
        order=["Good Credit", "Bad Credit"],
        palette={"Good Credit": COLOR_GOOD, "Bad Credit": COLOR_BAD},
        legend=False,
        ax=axes[1],
        width=0.5,
    )
    axes[1].set_title("Age Spread & Median Comparison", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Age (Years)")
    fig.suptitle("Customer Age Distribution Analysis", fontsize=14, fontweight="bold", y=1.02)
    saved_charts["age_distribution"] = _save_fig(fig, out_dir / "02_age_distribution.png")

    # 3. Credit Amount Distribution by Credit Risk
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for cls, color in [(0, COLOR_GOOD), (1, COLOR_BAD)]:
        subset = df.loc[df[TARGET_COL] == cls, "credit_amount"]
        sns.histplot(
            subset,
            bins=22,
            kde=True,
            stat="density",
            color=color,
            alpha=0.40,
            label=f"{TARGET_SHORT_LABELS[cls]} (median {subset.median():,.0f} DM)",
            ax=axes[0],
        )
    axes[0].set_title("Credit Amount Distribution by Risk Class", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Credit Amount (DM)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    sns.boxplot(
        data=df,
        x="credit_risk_label",
        y="credit_amount",
        hue="credit_risk_label",
        order=["Good Credit", "Bad Credit"],
        palette={"Good Credit": COLOR_GOOD, "Bad Credit": COLOR_BAD},
        legend=False,
        ax=axes[1],
        width=0.5,
    )
    axes[1].set_title("Credit Amount Spread & Outliers", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Credit Amount (DM)")
    fig.suptitle("Credit Amount Distribution Analysis", fontsize=14, fontweight="bold", y=1.02)
    saved_charts["credit_amount_distribution"] = _save_fig(fig, out_dir / "03_credit_amount_distribution.png")

    # 4. Employment Duration Analysis
    emp_tbl = _group_risk_table(df, "employment_duration", order=CATEGORY_DISPLAY_ORDER["employment_duration"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    x = np.arange(len(emp_tbl))
    axes[0].bar(x, emp_tbl["good_count"], color=COLOR_GOOD, label="Good Credit")
    axes[0].bar(x, emp_tbl["bad_count"], bottom=emp_tbl["good_count"], color=COLOR_BAD, label="Bad Credit")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(emp_tbl["employment_duration"], rotation=22, ha="right")
    axes[0].set_ylabel("Customers")
    axes[0].set_title("Volume by Employment Duration", fontsize=12, fontweight="bold")
    axes[0].legend()

    bars = axes[1].bar(x, emp_tbl["bad_rate_pct"], color=ACCENT_CYAN, width=0.58)
    axes[1].axhline(overall_bad_rate, color=COLOR_AMBER, linestyle="--", linewidth=1.4, label=f"Portfolio Avg ({overall_bad_rate:.1f}%)")
    for bar, val in zip(bars, emp_tbl["bad_rate_pct"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(emp_tbl["employment_duration"], rotation=22, ha="right")
    axes[1].set_ylabel("Bad Credit Rate (%)")
    axes[1].set_ylim(0, max(emp_tbl["bad_rate_pct"]) * 1.25)
    axes[1].set_title("Bad Credit Rate by Employment Duration", fontsize=12, fontweight="bold")
    axes[1].legend()
    fig.suptitle("Present Employment Duration & Credit Risk", fontsize=14, fontweight="bold", y=1.02)
    saved_charts["employment_duration_analysis"] = _save_fig(fig, out_dir / "04_employment_duration_analysis.png")

    # 5. Housing Category Analysis
    house_tbl = _group_risk_table(df, "housing", order=CATEGORY_DISPLAY_ORDER["housing"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    xh = np.arange(len(house_tbl))
    axes[0].bar(xh, house_tbl["good_count"], color=COLOR_GOOD, label="Good Credit")
    axes[0].bar(xh, house_tbl["bad_count"], bottom=house_tbl["good_count"], color=COLOR_BAD, label="Bad Credit")
    axes[0].set_xticks(xh)
    axes[0].set_xticklabels(house_tbl["housing"])
    axes[0].set_ylabel("Customers")
    axes[0].set_title("Volume by Housing Category", fontsize=12, fontweight="bold")
    axes[0].legend()

    bars = axes[1].bar(xh, house_tbl["bad_rate_pct"], color=ACCENT_BLUE, width=0.52)
    axes[1].axhline(overall_bad_rate, color=COLOR_AMBER, linestyle="--", linewidth=1.4, label=f"Portfolio Avg ({overall_bad_rate:.1f}%)")
    for bar, val in zip(bars, house_tbl["bad_rate_pct"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[1].set_xticks(xh)
    axes[1].set_xticklabels(house_tbl["housing"])
    axes[1].set_ylabel("Bad Credit Rate (%)")
    axes[1].set_ylim(0, max(house_tbl["bad_rate_pct"]) * 1.25)
    axes[1].set_title("Bad Credit Rate by Housing Category", fontsize=12, fontweight="bold")
    axes[1].legend()
    fig.suptitle("Housing Category & Credit Risk Analysis", fontsize=14, fontweight="bold", y=1.02)
    saved_charts["housing_category_analysis"] = _save_fig(fig, out_dir / "05_housing_category_analysis.png")

    # 6. Purpose of Credit Analysis
    purp_tbl = _group_risk_table(df, "purpose")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    yp = np.arange(len(purp_tbl))
    axes[0].barh(yp, purp_tbl["good_count"], color=COLOR_GOOD, label="Good Credit")
    axes[0].barh(yp, purp_tbl["bad_count"], left=purp_tbl["good_count"], color=COLOR_BAD, label="Bad Credit")
    axes[0].set_yticks(yp)
    axes[0].set_yticklabels(purp_tbl["purpose"])
    axes[0].set_xlabel("Customers")
    axes[0].set_title("Loan Volume by Purpose", fontsize=12, fontweight="bold")
    axes[0].legend()

    bar_colors = [COLOR_BAD if r >= overall_bad_rate else ACCENT_CYAN for r in purp_tbl["bad_rate_pct"]]
    bars = axes[1].barh(yp, purp_tbl["bad_rate_pct"], color=bar_colors)
    axes[1].axvline(overall_bad_rate, color=COLOR_AMBER, linestyle="--", linewidth=1.4, label=f"Portfolio Avg ({overall_bad_rate:.1f}%)")
    for bar, val, n in zip(bars, purp_tbl["bad_rate_pct"], purp_tbl["total"]):
        axes[1].text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}% (n={n})", va="center", fontsize=9)
    axes[1].set_yticks(yp)
    axes[1].set_yticklabels(purp_tbl["purpose"])
    axes[1].set_xlabel("Bad Credit Rate (%)")
    axes[1].set_xlim(0, max(purp_tbl["bad_rate_pct"]) * 1.28)
    axes[1].set_title("Bad Credit Rate by Purpose", fontsize=12, fontweight="bold")
    axes[1].legend()
    fig.suptitle("Purpose of Credit — Volume & Risk Profile", fontsize=14, fontweight="bold", y=1.02)
    saved_charts["purpose_of_credit_analysis"] = _save_fig(fig, out_dir / "06_purpose_of_credit_analysis.png")

    # 7. Risk Distribution Across Key Customer Groups (2x2 grid)
    df["age_group"] = pd.cut(
        df["age_years"],
        bins=[18, 25, 35, 45, 55, 100],
        labels=["19–25", "26–35", "36–45", "46–55", "56+"],
    ).astype(str)

    panels = [
        ("checking_status", "Checking Account Status", CATEGORY_DISPLAY_ORDER["checking_status"]),
        ("savings_status", "Savings Account / Bonds", CATEGORY_DISPLAY_ORDER["savings_status"]),
        ("credit_history", "Credit History", None),
        ("age_group", "Age Group (Years)", ["19–25", "26–35", "36–45", "46–55", "56+"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    for ax, (col, title, ord_vals) in zip(axes.flat, panels):
        tbl = _group_risk_table(df, col, order=ord_vals)
        yy = np.arange(len(tbl))
        colors_g = [COLOR_BAD if r >= overall_bad_rate else ACCENT_CYAN for r in tbl["bad_rate_pct"]]
        ax.barh(yy, tbl["bad_rate_pct"], color=colors_g)
        ax.axvline(overall_bad_rate, color=COLOR_AMBER, linestyle="--", linewidth=1.3, label=f"Avg {overall_bad_rate:.1f}%")
        for i, (r, n) in enumerate(zip(tbl["bad_rate_pct"], tbl["total"])):
            ax.text(r + 0.8, i, f"{r:.1f}% (n={n})", va="center", fontsize=8.8)
        ax.set_yticks(yy)
        ax.set_yticklabels(tbl[col], fontsize=9)
        ax.set_xlim(0, max(tbl["bad_rate_pct"]) * 1.32)
        ax.set_xlabel("Bad Credit Rate (%)")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Bad Credit Risk Rate Across Key Customer Segments", fontsize=14, fontweight="bold", y=1.01)
    saved_charts["risk_across_customer_groups"] = _save_fig(fig, out_dir / "07_risk_across_customer_groups.png")

    # 8. Correlation Analysis for Numerical Features (+ target)
    corr_cols = list(NUMERICAL_FEATURES) + [TARGET_COL]
    corr_df = clean_df[corr_cols].corr()
    rename_corr = {c: FEATURE_DISPLAY_NAMES[c].replace(" (1 = Bad / High Risk)", "") for c in corr_cols}
    corr_df = corr_df.rename(index=rename_corr, columns=rename_corr)

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    sns.heatmap(
        corr_df,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap=sns.diverging_palette(220, 15, as_cmap=True),
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.6,
        linecolor=BG_DARK,
        cbar_kws={"shrink": 0.82, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Numerical Features & Credit Risk Correlation Matrix", fontsize=13.5, fontweight="bold", pad=14)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    saved_charts["numerical_correlation_heatmap"] = _save_fig(fig, out_dir / "08_numerical_correlation_heatmap.png")

    # Export exact summary statistics
    summary: dict[str, Any] = {
        "n_rows": int(len(df)),
        "overall_bad_credit_count": int(df[TARGET_COL].sum()),
        "overall_good_credit_count": int((df[TARGET_COL] == 0).sum()),
        "overall_bad_credit_rate_pct": round(overall_bad_rate, 2),
        "age_stats_by_risk": {
            TARGET_SHORT_LABELS[cls]: {
                "mean": round(float(df.loc[df[TARGET_COL] == cls, "age_years"].mean()), 2),
                "median": round(float(df.loc[df[TARGET_COL] == cls, "age_years"].median()), 2),
                "std": round(float(df.loc[df[TARGET_COL] == cls, "age_years"].std()), 2),
            }
            for cls in (0, 1)
        },
        "credit_amount_stats_by_risk": {
            TARGET_SHORT_LABELS[cls]: {
                "mean": round(float(df.loc[df[TARGET_COL] == cls, "credit_amount"].mean()), 2),
                "median": round(float(df.loc[df[TARGET_COL] == cls, "credit_amount"].median()), 2),
                "min": int(df.loc[df[TARGET_COL] == cls, "credit_amount"].min()),
                "max": int(df.loc[df[TARGET_COL] == cls, "credit_amount"].max()),
            }
            for cls in (0, 1)
        },
        "employment_duration_risk": emp_tbl[["employment_duration", "total", "bad_count", "bad_rate_pct"]]
        .assign(bad_rate_pct=lambda t: t["bad_rate_pct"].round(2))
        .to_dict(orient="records"),
        "housing_risk": house_tbl[["housing", "total", "bad_count", "bad_rate_pct"]]
        .assign(bad_rate_pct=lambda t: t["bad_rate_pct"].round(2))
        .to_dict(orient="records"),
        "purpose_risk": purp_tbl[["purpose", "total", "bad_count", "bad_rate_pct"]]
        .assign(bad_rate_pct=lambda t: t["bad_rate_pct"].round(2))
        .sort_values("bad_rate_pct", ascending=False)
        .to_dict(orient="records"),
        "target_correlations": {
            col: round(float(clean_df[col].corr(clean_df[TARGET_COL])), 4) for col in NUMERICAL_FEATURES
        },
        "charts_saved": saved_charts,
    }

    summary_path = out_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


if __name__ == "__main__":
    result = generate_eda_reports()
    print(f"Generated {len(result['charts_saved'])} EDA charts in {DEFAULT_EDA_DIR}")
    for name, path in result["charts_saved"].items():
        print(f"  - {name}: {path}")
