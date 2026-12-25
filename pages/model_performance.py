"""Model Performance Page — Real CV & Test Metrics, Confusion Matrix, ROC Curves & Features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import PALETTE
from src.ui_theme import (
    apply_plotly_theme,
    load_evaluation_artifacts,
    render_disclaimer,
    render_kpi_card,
    render_page_hero,
)

MODEL_COLORS = {
    "Logistic Regression": PALETTE["cyan"],
    "Decision Tree": PALETTE["medium"],
    "Random Forest": PALETTE["blue_light"],
}

render_page_hero(
    eyebrow="Model Governance & Evaluation",
    title="Machine Learning Model Performance",
    subtitle=(
        "Unbiased comparison of Logistic Regression, Decision Tree, and Random Forest trained "
        "on stratified 80/20 splits with 5-fold cross-validation and leakage-free preprocessing pipelines."
    ),
)

try:
    eval_data, comp_df, clf_text = load_evaluation_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

selected_name = eval_data["selected_model"]
models_dict = eval_data["models"]
sel_res = models_dict[selected_name]
tm = sel_res["test_metrics"]
cm_sel = sel_res["cv_metrics"]
split = eval_data["split"]

st.markdown(
    f"""
    <div class="surface-card">
        <span class="risk-badge badge-low">Selected Pipeline</span>
        <span style="font-size:1.15rem; font-weight:700; color:#F8FAFC; margin-left:0.6rem;">{selected_name}</span>
        <p style="font-size:0.88rem; color:#CBD5E1; margin:0.45rem 0 0 0;">
            {eval_data['selection_criterion']} | Positive Class: <strong>1 = Bad Credit (High Risk)</strong> |
            Split: <strong>{split['n_train']} train / {split['n_test']} test</strong> (random_state={split['random_state']},
            Bad rate={split['test_bad_rate'] * 100:.1f}%) | Decision Threshold: <strong>{eval_data['decision_threshold']:.2f}</strong>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI row for the selected model's actual held-out test metrics
k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    render_kpi_card("CV ROC-AUC", f"{cm_sel['roc_auc_mean']:.4f}", f"± {cm_sel['roc_auc_std']:.4f} (5-fold)", accent="cyan")
with k2:
    render_kpi_card("Test ROC-AUC", f"{tm['roc_auc']:.4f}", "Held-out test set", accent="blue")
with k3:
    render_kpi_card("Test Accuracy", f"{tm['accuracy']:.4f}", f"n = {split['n_test']}", accent="good")
with k4:
    render_kpi_card("Precision (Bad)", f"{tm['precision']:.4f}", "Positive class = 1", accent="medium")
with k5:
    render_kpi_card("Recall (Bad)", f"{tm['recall']:.4f}", "Bad credit caught", accent="high")
with k6:
    render_kpi_card("F1-Score (Bad)", f"{tm['f1_score']:.4f}", f"UCI Cost: {tm['uci_cost_score']}", accent="cyan")

st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

# Transparency callout noting Random Forest CV win vs Logistic Regression single-split nuance
if "Logistic Regression" in models_dict and selected_name == "Random Forest":
    lr_tm = models_dict["Logistic Regression"]["test_metrics"]
    lr_cv = models_dict["Logistic Regression"]["cv_metrics"]
    st.info(
        f"**Analytical Note:** **{selected_name}** achieved the highest 5-fold training CV ROC-AUC "
        f"(**{cm_sel['roc_auc_mean']:.4f}** vs. Logistic Regression **{lr_cv['roc_auc_mean']:.4f}**) "
        f"and was selected without peeking at the test set. On this single 200-row held-out test split, "
        f"Logistic Regression achieved a slightly higher ROC-AUC (**{lr_tm['roc_auc']:.4f}** vs. **{tm['roc_auc']:.4f}**) "
        f"and lower UCI misclassification cost (**{lr_tm['uci_cost_score']}** vs. **{tm['uci_cost_score']}**)."
    )

# ROC Curves + Confusion Matrix side by side
c_roc, c_cm = st.columns([1.22, 1.0])

with c_roc:
    fig_roc = go.Figure()
    for name, res in models_dict.items():
        auc_val = res["test_metrics"]["roc_auc"]
        is_sel = name == selected_name
        fig_roc.add_trace(
            go.Scatter(
                x=res["roc_curve"]["fpr"],
                y=res["roc_curve"]["tpr"],
                mode="lines",
                name=f"{name}{' ★' if is_sel else ''} (AUC = {auc_val:.4f})",
                line={"color": MODEL_COLORS.get(name, "#CBD5E1"), "width": 3.4 if is_sel else 2.2},
                hovertemplate=f"<b>{name}</b><br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
            )
        )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.5000)",
            line={"color": "#64748B", "width": 1.6, "dash": "dash"},
        )
    )
    apply_plotly_theme(fig_roc, height=410, title="ROC Curves — Held-Out Test Set (Positive = Bad Credit)")
    fig_roc.update_xaxes(title="False Positive Rate (Good flagged as Bad)", range=[0, 1])
    fig_roc.update_yaxes(title="True Positive Rate / Recall (Bad caught)", range=[0, 1.02])
    fig_roc.update_layout(legend={"orientation": "h", "y": -0.22, "x": 0.02})
    st.plotly_chart(fig_roc, width="stretch")

with c_cm:
    model_names = list(models_dict.keys())
    default_idx = model_names.index(selected_name) if selected_name in model_names else 0
    cm_choice = st.selectbox("Inspect Confusion Matrix For:", options=model_names, index=default_idx)
    cm_vals = np.array(models_dict[cm_choice]["confusion_matrix"])
    cm_cost = models_dict[cm_choice]["test_metrics"]["uci_cost_score"]
    tn, fp, fn, tp = (int(v) for v in cm_vals.ravel())

    labels_txt = [
        [f"TN = {tn}<br>(Correct Good)", f"FP = {fp}<br>(Cost ×1 = {fp})"],
        [f"FN = {fn}<br>(Cost ×5 = {fn*5})", f"TP = {tp}<br>(Caught Bad)"],
    ]
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm_vals,
            x=["Predicted Good (0)", "Predicted Bad (1)"],
            y=["Actual Good (0)", "Actual Bad (1)"],
            colorscale=[[0.0, "#0F2442"], [0.5, "#1D4ED8"], [1.0, "#06B6D4"]],
            text=labels_txt,
            texttemplate="%{text}",
            textfont={"size": 13, "color": "#F8FAFC"},
            showscale=False,
            hovertemplate="%{y} | %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    apply_plotly_theme(fig_cm, height=345, title=f"{cm_choice} — Confusion Matrix (UCI Cost: {cm_cost})")
    fig_cm.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_cm, width="stretch")

# Model Comparison Bar Chart
metric_keys = ["test_accuracy", "test_precision_bad", "test_recall_bad", "test_f1_bad", "test_roc_auc", "cv_roc_auc_mean"]
metric_labels = ["Accuracy", "Precision (Bad)", "Recall (Bad)", "F1-Score (Bad)", "Test ROC-AUC", "CV ROC-AUC"]

fig_comp = go.Figure()
for _, row in comp_df.iterrows():
    m_name = row["model"]
    fig_comp.add_trace(
        go.Bar(
            name=m_name,
            x=metric_labels,
            y=[row[k] for k in metric_keys],
            marker_color=MODEL_COLORS.get(m_name, "#94A3B8"),
            text=[f"{row[k]:.3f}" for k in metric_keys],
            textposition="outside",
        )
    )
apply_plotly_theme(fig_comp, height=390, title="Side-by-Side Model Metrics Comparison")
fig_comp.update_layout(barmode="group", yaxis={"range": [0, 1.05], "title": "Score"}, legend={"orientation": "h", "y": -0.20})
st.plotly_chart(fig_comp, width="stretch")

# Feature Importance & Detailed Table
f_col, t_col = st.columns([1.1, 1.0])

with f_col:
    fi_list = sel_res.get("top_features", [])
    if fi_list:
        fi_df = pd.DataFrame(fi_list).iloc[::-1]
        is_coef = fi_df["type"].iloc[0] == "abs_coefficient"
        x_vals = fi_df["signed_value"] if is_coef else fi_df["importance"]
        colors = (
            [PALETTE["high"] if v > 0 else PALETTE["good"] for v in x_vals]
            if is_coef
            else PALETTE["cyan"]
        )
        fig_fi = go.Figure(
            go.Bar(
                x=x_vals,
                y=fi_df["feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:.3f}" for v in x_vals],
                textposition="outside",
            )
        )
        apply_plotly_theme(
            fig_fi,
            height=450,
            title=f"{selected_name} — Top 15 Encoded Feature Importances",
        )
        fig_fi.update_xaxes(title="Signed Coefficient" if is_coef else "Gini Importance")
        st.plotly_chart(fig_fi, width="stretch")

with t_col:
    st.markdown("#### Full Evaluation Comparison Table")
    display_comp = comp_df.rename(
        columns={
            "model": "Model",
            "cv_roc_auc_mean": "CV ROC-AUC",
            "cv_roc_auc_std": "CV Std",
            "cv_f1_mean": "CV F1",
            "test_accuracy": "Test Acc",
            "test_precision_bad": "Precision (Bad)",
            "test_recall_bad": "Recall (Bad)",
            "test_f1_bad": "F1 (Bad)",
            "test_roc_auc": "Test ROC-AUC",
            "uci_cost_score": "UCI Cost",
        }
    )[
        [
            "Model",
            "CV ROC-AUC",
            "CV Std",
            "Test Acc",
            "Precision (Bad)",
            "Recall (Bad)",
            "F1 (Bad)",
            "Test ROC-AUC",
            "UCI Cost",
        ]
    ]
    st.dataframe(display_comp, width="stretch", hide_index=True)

    with st.expander("View Full Text Classification Reports", expanded=False):
        st.code(clf_text, language="text")

    st.download_button(
        "Download Comparison CSV",
        data=comp_df.to_csv(index=False).encode("utf-8"),
        file_name="model_comparison.csv",
        mime="text/csv",
        width="stretch",
    )

render_disclaimer()
