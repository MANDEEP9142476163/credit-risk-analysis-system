"""About Project Page — Objective, Stack, Architecture, Modules & Educational Disclaimer."""

from __future__ import annotations

import streamlit as st

from src.ui_theme import load_model_bundle_cached, render_disclaimer, render_page_hero

render_page_hero(
    eyebrow="Capstone Documentation",
    title="About Credit Risk Analysis System",
    subtitle=(
        "End-to-end banking analytics and machine learning capstone project built on real "
        "credit data with leakage-free pipelines, transparent evaluation, and configurable decision thresholds."
    ),
)

c1, c2 = st.columns([1.25, 1.0])
with c1:
    st.markdown(
        """
        <div class="surface-card">
            <div class="surface-card-title">Project Objective</div>
            <p style="color:#CBD5E1; font-size:0.93rem; line-height:1.58; margin:0;">
                Develop an end-to-end, production-structured Data Science web application that analyzes
                applicant financial attributes, predicts credit default risk (<strong>Bad Credit = positive class 1</strong>),
                quantifies calibrated risk probabilities, compares classical ML classifiers rigorously, and
                produces transparent, threshold-driven loan recommendations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div class="surface-card">
            <div class="surface-card-title">Dataset & Cost Asymmetry</div>
            <ul style="color:#CBD5E1; font-size:0.9rem; line-height:1.55; margin:0; padding-left:1.15rem;">
                <li><strong>Source:</strong> UCI Statlog (German Credit Data), ID <code>144</code></li>
                <li><strong>Dimensions:</strong> 1,000 instances × 20 features + target (<code>class</code>)</li>
                <li><strong>Class Mapping:</strong> Original <code>1</code> (Good, 700) → <code>0</code>; Original <code>2</code> (Bad, 300) → <code>1</code></li>
                <li><strong>Cost Matrix:</strong> False Negative cost = <strong>5</strong> vs. False Positive cost = <strong>1</strong></li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("### End-to-End Machine Learning Workflow")
steps = [
    ("Step 1", "Ingestion & Audit", "Fetch UCI ID 144 via ucimlrepo (with system-CA SSL fallback & CSV upload option), cache locally, check schema, missing values, and duplicates."),
    ("Step 2", "Leakage-Free Prep", "Stratified 80/20 split (random_state=42). ColumnTransformer handles median/mode imputation, OneHotEncoder, and StandardScaler inside each pipeline."),
    ("Step 3", "EDA & Profiling", "8 saved banking-themed visual reports plus interactive Plotly analytics across age, credit amount, purpose, housing, employment, and correlations."),
    ("Step 4", "Model Training", "Compare Logistic Regression, Decision Tree, and Random Forest using class_weight='balanced' and 5-fold Stratified CV on training data only."),
    ("Step 5", "Evaluation & Save", "Select best model by CV ROC-AUC, audit held-out test metrics, confusion matrix, ROC curve, UCI cost score, and persist via Joblib."),
    ("Step 6", "Scoring & Policy", "Streamlit dashboard loads the saved pipeline, predicts applicant Bad Credit probability, and maps it to centralized Approve / Review / Reject thresholds."),
]
w_cols1 = st.columns(3)
for col, (num, title, desc) in zip(w_cols1, steps[:3]):
    with col:
        st.markdown(
            f'<div class="workflow-step"><div class="workflow-step-num">{num}</div>'
            f'<div class="workflow-step-title">{title}</div>'
            f'<div class="workflow-step-desc">{desc}</div></div>',
            unsafe_allow_html=True,
        )
st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
w_cols2 = st.columns(3)
for col, (num, title, desc) in zip(w_cols2, steps[3:]):
    with col:
        st.markdown(
            f'<div class="workflow-step"><div class="workflow-step-num">{num}</div>'
            f'<div class="workflow-step-title">{title}</div>'
            f'<div class="workflow-step-desc">{desc}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:0.7rem;'></div>", unsafe_allow_html=True)

m_col, t_col = st.columns([1.25, 1.0])
with m_col:
    st.markdown("### Application Modules & Code Structure")
    st.dataframe(
        [
            {"Module / Folder": "app.py", "Role": "Main Streamlit entrypoint, multipage navigation, and central sidebar thresholds."},
            {"Module / Folder": "src/config.py", "Role": "Centralized RiskThresholds policy, paths, color palette, and disclaimer text."},
            {"Module / Folder": "src/features.py", "Role": "Official UCI ID 144 column names, category labels, and target mapping."},
            {"Module / Folder": "src/data_loader.py", "Role": "UCI live fetch, SSL fallback, local caching, CSV upload validation, and inspection."},
            {"Module / Folder": "src/preprocessing.py", "Role": "Reusable ColumnTransformer & stratified split helpers preventing data leakage."},
            {"Module / Folder": "src/eda.py", "Role": "Generates 8 saved EDA plots and JSON stats in reports/eda/."},
            {"Module / Folder": "src/train.py", "Role": "Trains/compares 3 classifiers, evaluates test set, and saves Joblib pipeline."},
            {"Module / Folder": "src/predict.py", "Role": "Loads saved pipeline & metadata for single and batch probability inference."},
            {"Module / Folder": "src/recommendations.py", "Role": "Threshold-driven Approve/Review/Reject policy & rule-based risk signals."},
            {"Module / Folder": "pages/", "Role": "6 connected Streamlit views: Dashboard, Risk Prediction, Analytics, Performance, Explorer, About."},
        ],
        width="stretch",
        hide_index=True,
    )

with t_col:
    st.markdown("### Technology Stack")
    st.markdown(
        """
        <div class="surface-card">
            <ul style="color:#CBD5E1; font-size:0.9rem; line-height:1.7; margin:0; padding-left:1.15rem;">
                <li><strong>Core Language:</strong> Python 3.15</li>
                <li><strong>Web Framework:</strong> Streamlit (Multipage <code>st.navigation</code>)</li>
                <li><strong>Data Stack:</strong> Pandas, NumPy</li>
                <li><strong>Machine Learning:</strong> Scikit-learn, Joblib</li>
                <li><strong>Visualization:</strong> Plotly, Matplotlib, Seaborn</li>
                <li><strong>Dataset Client:</strong> <code>ucimlrepo</code> (UCI ML Repository)</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        _, meta, _ = load_model_bundle_cached()
        st.markdown(
            f"""
            <div class="surface-card">
                <div class="surface-card-title">Current Saved Model Snapshot</div>
                <div style="color:#CBD5E1; font-size:0.88rem; line-height:1.6;">
                    <div>Model: <strong>{meta['model_name']}</strong></div>
                    <div>Raw → Encoded Features: <strong>{meta['n_features_raw']} → {meta['n_features_transformed']}</strong></div>
                    <div>5-Fold CV ROC-AUC: <strong>{meta['cv_metrics']['roc_auc_mean']:.4f} ± {meta['cv_metrics']['roc_auc_std']:.4f}</strong></div>
                    <div>Held-Out Test ROC-AUC: <strong>{meta['test_metrics']['roc_auc']:.4f}</strong></div>
                    <div>Held-Out Test Recall (Bad): <strong>{meta['test_metrics']['recall']:.4f}</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except FileNotFoundError:
        pass

render_disclaimer()
