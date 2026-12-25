# Credit Risk Analysis System

An end-to-end Data Science & Machine Learning web application built with **Python, Scikit-learn, Plotly, and Streamlit** to analyze customer financial profiles, predict credit risk probabilities, compare classification models, and generate threshold-driven loan recommendations using the **UCI Statlog (German Credit Data)** dataset (ID `144`).

> **Educational Disclaimer:** Risk probabilities and Approve / Review / Reject suggestions produced by this application are educational model-based estimates trained on historical public data (`1,000` records). They are **not** financial advice, regulatory credit scores, or actual bank lending decisions.

---

## Key Features

- **Executive Dashboard:** Real dataset KPIs (`1,000` customers, `700` Good Credit, `300` Bad Credit, `30.0%` high-risk rate), credit amount & age group risk charts, purpose risk ranking, and live portfolio risk bands under active thresholds.
- **Customer Risk Prediction:** Dynamic 20-feature form generated from `models/feature_info.json`, optional real UCI row pre-fill, strict validation, Bad-Credit & Est. Good-Credit probabilities, interactive Plotly **Risk Gauge**, and descriptive risk signals / strengths.
- **Centralized Loan Recommendation Policy:** Configurable **Decision Thresholds** in the sidebar (`Approve < 30%`, `Review 30%–<55%`, `Reject ≥ 55%` by default) with automatic overlap protection and one-click reset.
- **Interactive Data Analytics:** Filterable Plotly EDA (Distributions, Segment Risk Analysis, Correlation Heatmap) plus a gallery of 8 saved Matplotlib/Seaborn report charts in `reports/eda/`.
- **Model Performance & Governance:** Cross-validation vs. held-out test metrics across **Logistic Regression**, **Decision Tree**, and **Random Forest**, interactive ROC curves, switchable Confusion Matrix with official UCI Cost Score (`FP×1 + FN×5`), feature importances, and classification reports.
- **Dataset Explorer:** Interactive filtering, toggle between human-readable labels and raw UCI codes, missing/duplicate quality audit, validated CSV upload/revert fallback (never silently substitutes synthetic data), and filtered CSV export.
- **Automated QA Suite:** `35` passing `pytest` checks covering data loading, preprocessing, training, persistence, edge cases, and all 6 Streamlit pages.

---

## Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Language** | Python (`3.15.2`) |
| **Web Application** | Streamlit (`1.69.0`, `st.navigation` multipage) |
| **Data & Math** | Pandas (`3.1.2`), NumPy (`2.5.5`) |
| **Machine Learning** | Scikit-learn (`1.10.0`), Joblib (`1.6.0`) |
| **Visualization** | Plotly (`7.3.0`), Matplotlib (`3.11.2`), Seaborn (`0.13.2`) |
| **Dataset Retrieval** | `ucimlrepo` (`0.0.7`) |
| **Testing & Docs** | `pytest` (`9.2.0`), `python-pptx` (`1.0.2`) |

---

## Installation & Setup (Windows PowerShell)

1. **Clone or navigate to the project directory:**
   ```powershell
   cd credit-risk-analysis-system
   ```

2. **Create and activate a virtual environment (skip creation if `venv/` already exists):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## How to Run

1. **Generate EDA charts & summary statistics (optional — already pre-generated in `reports/eda/`):**
   ```powershell
   python -m src.eda
   ```

2. **Train, evaluate, and save the ML pipeline (optional — already saved in `models/`):**
   ```powershell
   python -m src.train
   ```

3. **Launch the Streamlit dashboard:**
   ```powershell
   streamlit run app.py
   ```
   Open `http://127.0.0.1:8501` in your browser.

4. **Run the automated QA test suite:**
   ```powershell
   pytest -v
   ```

---

## Dataset Information

- **Name:** Statlog (German Credit Data)
- **Source:** [UCI Machine Learning Repository (ID 144)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
- **Dimensions:** `1,000` instances × `20` features (`7` numeric, `13` categorical/binary) + `1` target (`class`)
- **Missing Values / Duplicates:** `0` missing values, `0` duplicates
- **Target Label Mapping:**
  - Original `1` (Good Credit) → **`0`** *(Low Risk / Negative Class — 700 rows, 70.0%)*
  - Original `2` (Bad Credit) → **`1`** *(High Risk / Positive Class — 300 rows, 30.0%)*
- **Official Cost Matrix:** False Negative (Bad predicted Good) = **`5`** vs. False Positive (Good predicted Bad) = **`1`**.
- **SSL Note:** On Windows environments where `certifi` lacks a system root CA, `src/data_loader.py` cleanly falls back to Python's default system SSL trust store (keeping full TLS verification enabled). If offline, the UI offers a validated CSV upload option without substituting synthetic data.

---

## Verified Model Evaluation Summary

Stratified 80/20 split (`800` train / `200` test, `random_state=42`), `class_weight="balanced"`, threshold `0.50`, positive class = **`1` (Bad Credit)**. Model selected strictly by highest **5-fold Stratified CV ROC-AUC** on training data only:

| Model | 5-Fold CV ROC-AUC | Test Accuracy | Precision (Bad) | Recall (Bad) | F1-Score (Bad) | Test ROC-AUC | UCI Cost (`FP×1 + FN×5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest ★ (Selected)** | **0.7952 ± 0.0424** | 0.7300 | 0.5375 | 0.7167 | 0.6143 | 0.7962 | 122 |
| Logistic Regression | 0.7687 ± 0.0530 | 0.7500 | 0.5581 | 0.8000 | 0.6575 | 0.8058 | 98 |
| Decision Tree | 0.7025 ± 0.0528 | 0.5900 | 0.3830 | 0.6000 | 0.4675 | 0.6267 | 178 |

*Note: On this single 200-row held-out test split, Logistic Regression scored slightly higher on Test ROC-AUC (`0.8058` vs. `0.7962`) and lower UCI Cost (`98` vs. `122`). Random Forest was selected strictly by cross-validated training AUC (`0.7952` vs. `0.7687`) to avoid test-set peeking.*

---

## Application Screenshots

| Dashboard Home | Risk Prediction (Row #1 Analyzed) |
| :---: | :---: |
| ![Dashboard](reports/screenshots/01_dashboard.png) | ![Risk Prediction](reports/screenshots/02_risk_prediction.png) |

| Data Analytics | Model Performance |
| :---: | :---: |
| ![Data Analytics](reports/screenshots/03_data_analytics.png) | ![Model Performance](reports/screenshots/04_model_performance.png) |

| Dataset Explorer | About Project |
| :---: | :---: |
| ![Dataset Explorer](reports/screenshots/05_dataset_explorer.png) | ![About Project](reports/screenshots/06_about_project.png) |

---

## Project Structure

```text
Credit-Risk-Analysis-System/
├── .gitignore
├── .streamlit/
│   └── config.toml                 # Dark navy/cyan Streamlit theme & security config
├── app.py                          # Multipage entrypoint & central sidebar thresholds
├── requirements.txt                # Python dependencies
├── README.md                       # Documentation
├── assets/
│   └── styles.css                  # Custom banking analytics CSS theme
├── data/
│   ├── german_credit_raw.csv       # Cached UCI Statlog German Credit dataset (79 KB, ID 144)
│   └── dataset_metadata.json       # Fetch metadata & source URL
├── models/
│   ├── credit_risk_model.joblib    # Saved complete Pipeline (preprocessor + Random Forest)
│   ├── model_metadata.json         # Selected model metrics, split info & hyperparameters
│   └── feature_info.json           # Dynamic UI options, numeric bounds & label mappings
├── src/
│   ├── config.py                   # Centralized RiskThresholds, paths, palette & disclaimer
│   ├── features.py                 # Official UCI schema, target mapping & code labels
│   ├── data_loader.py              # UCI live fetch (system-CA fallback) & CSV upload validation
│   ├── preprocessing.py            # Leakage-free ColumnTransformer & stratified split
│   ├── eda.py                      # Generates 8 EDA charts & eda_summary.json
│   ├── train.py                    # Compares LogReg, DT, RF; evaluates & persists best pipeline
│   ├── predict.py                  # Single & batch risk probability inference helpers
│   ├── recommendations.py          # Approve / Review / Reject policy & risk signals
│   └── ui_theme.py                 # Cached loaders, Plotly styling & KPI card helpers
├── pages/
│   ├── dashboard.py                # Executive KPIs & interactive portfolio risk charts
│   ├── risk_prediction.py          # Dynamic 20-feature form, gauge & recommendation view
│   ├── data_analytics.py           # Filterable Plotly EDA & saved EDA gallery
│   ├── model_performance.py        # ROC curves, switchable confusion matrix & feature chart
│   ├── dataset_explorer.py         # Data filtering, quality audit, CSV upload & download
│   └── about_project.py            # Objective, workflow, architecture & disclaimer
├── reports/
│   ├── PROJECT_REPORT.md           # Full capstone project report
│   ├── DEMO_VIDEO_SCRIPT.md        # 3.5-minute walkthrough & narration script
│   ├── Credit_Risk_Analysis_System_Presentation.pptx  # 14-slide presentation deck
│   ├── model_comparison.csv
│   ├── model_evaluation.json
│   ├── classification_reports.txt
│   ├── eda/                        # 8 static EDA PNGs + eda_summary.json
│   ├── evaluation/                 # 4 static evaluation PNGs
│   └── screenshots/                # 6 actual live screenshots of all dashboard pages
└── tests/
    ├── test_data_and_preprocessing.py
    ├── test_ml_and_predictions.py
    └── test_streamlit_app.py       # 35/35 pytest checks passing (0 warnings)
```
