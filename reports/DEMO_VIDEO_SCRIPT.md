# Demo Video Script — Credit Risk Analysis System

- **Target Duration:** ~3 minutes 30 seconds
- **Resolution:** 1920 × 1080 (Full HD, browser zoomed to 100%)
- **URL:** `http://127.0.0.1:8501`
- **Recording Tip:** Keep the sidebar expanded throughout the demo. Pause 1–2 seconds on each chart and KPI row after switching pages.

---

## Segment 1 — Opening & Problem Statement (0:00 – 0:25)
- **Screen:** Start on **Dashboard** home (`http://127.0.0.1:8501`).
- **Voiceover:**
  > "Welcome to the **Credit Risk Analysis System**, an end-to-end machine learning web application built with Python, Scikit-learn, Plotly, and Streamlit. Credit lenders face an asymmetric risk challenge: approving a high-risk borrower who defaults costs far more than declining a good applicant. This system analyzes real applicant financial profiles from the UCI Statlog German Credit dataset, estimates the probability of Bad Credit, and generates transparent, threshold-based loan recommendations."

---

## Segment 2 — Executive Dashboard & Central Thresholds (0:25 – 1:00)
- **Actions:**
  1. Hover briefly over the 5 KPI cards (`1,000` Total Customers, `700` Good Credit, `300` Bad Credit, `30.0%` High-Risk Rate, `Random Forest` ROC-AUC `0.7962` / CV `0.7952`).
  2. Scroll down to show the **Good vs. Bad Credit donut**, **Credit Amount Distribution**, **Age Group Volume & Bad Credit Rate**, and **Bad Credit Rate by Purpose** charts.
  3. Expand **Decision Thresholds** in the sidebar and adjust the sliders slightly (e.g., `0.25` and `0.50`) so viewers see the **Model-Predicted Risk Category Distribution** update live, then click **Reset Defaults**.
- **Voiceover:**
  > "Every metric on this dashboard comes directly from the real UCI dataset—no hardcoded or synthetic figures. Here we see the 70/30 class split across 1,000 customers, higher credit amounts and younger average ages among Bad Credit records, and elevated default rates for Education and New Car loans. Notice the centralized Decision Thresholds control in the sidebar: changing the Approve and Reject cutoffs updates both the portfolio risk bands here and the loan recommendation logic across the app."

---

## Segment 3 — Customer Risk Prediction & Loan Recommendation (1:00 – 1:55)
- **Actions:**
  1. Navigate to **Risk Prediction** in the sidebar.
  2. Expand **Optional: Pre-fill from a Real Dataset Record**.
  3. Enter Row Index `1` (actual Bad Credit record) and click **Load Record into Form** — point out the inputs updating automatically.
  4. Click **Analyze Credit Risk**.
  5. Highlight the Risk Category badge, Bad-Credit Probability (`54.9%`), Est. Good-Credit Probability (`45.1%`), interactive **Risk Gauge**, **Review Manually** banner, **Observed Risk Signals**, and **Protective Financial Strengths**.
  6. Repeat quickly with Row Index `10` (high-risk profile, `76.8%` → **Reject Application**) or Row Index `0` (low-risk profile, `19.0%` → **Approve Loan**).
- **Voiceover:**
  > "On the Risk Prediction page, all 20 applicant attributes and dropdown options are generated dynamically from our saved `feature_info.json` metadata. Let's load real dataset record number 1—historically a Bad Credit applicant—and click Analyze Credit Risk. Our saved Random Forest pipeline runs inside a single Scikit-learn Pipeline, handles encoding and imputation automatically, and returns a 54.9% Bad Credit probability, placing this profile in the Medium Risk band for manual review alongside transparent risk signals. Loading Row 0 gives a 19.0% risk estimate for an Approve Loan recommendation, while Row 10 flags 76.8% risk for Reject Application. Remember, these are educational estimates, not actual bank decisions."

---

## Segment 4 — Interactive Data Analytics (1:55 – 2:20)
- **Actions:**
  1. Navigate to **Data Analytics**.
  2. Toggle the **Housing Category** or **Credit Risk Filter** briefly.
  3. Click across the **Distributions**, **Segment Risk Analysis** (switch dropdown to `Checking Account Status`), **Correlation Matrix**, and **Saved EDA Report Charts** tabs.
- **Voiceover:**
  > "The Data Analytics module provides interactive Plotly exploration with live segment filters across checking status, savings, employment duration, housing, loan purpose, and numerical correlations—plus a gallery of all eight high-resolution Matplotlib and Seaborn EDA reports exported by our offline analysis script."

---

## Segment 5 — Model Performance & Governance (2:20 – 2:55)
- **Actions:**
  1. Navigate to **Model Performance**.
  2. Show the KPI cards (`CV ROC-AUC 0.7952 ± 0.0424`, `Test ROC-AUC 0.7962`, `Accuracy 0.7300`, `Precision 0.5375`, `Recall 0.7167`, `F1 0.6143`, `UCI Cost 122`).
  3. Point out the **Analytical Note** comparing Random Forest vs. Logistic Regression.
  4. Switch the **Confusion Matrix** dropdown from **Random Forest** to **Logistic Regression** to display `[[102, 38], [12, 48]]` and UCI Cost `98`.
  5. Scroll to the **Top 15 Encoded Feature Importances** chart and comparison table.
- **Voiceover:**
  > "Model selection is strictly cross-validated on the 800-row training split to avoid peeking at the held-out 200-row test set. Random Forest won 5-fold CV ROC-AUC at 0.7952, while we also transparently report that Logistic Regression scored slightly higher on this single test split with ROC-AUC 0.8058 and lower UCI asymmetric cost of 98 versus 122. Decision Tree trailed at 0.6267 test ROC-AUC. Every metric, ROC curve, confusion matrix, and classification report comes directly from our saved evaluation artifacts."

---

## Segment 6 — Dataset Explorer, About Project & Closing (2:55 – 3:30)
- **Actions:**
  1. Navigate to **Dataset Explorer**, toggle between **Human-Readable Labels** and **Canonical Raw UCI Codes**, adjust one filter, and show **Download Filtered CSV** and the **Schema & Missing Values Audit** expander.
  2. Briefly open **About Project** to show the 6-step workflow, module architecture, and educational disclaimer.
- **Voiceover:**
  > "Finally, the Dataset Explorer lets reviewers audit the real records, verify zero missing values and zero duplicates, toggle between readable labels and raw UCI codes, upload a validated CSV, and export filtered subsets. The About Project page documents the full architecture, methodology, and disclaimer. The entire codebase is backed by 35 automated pytest checks passing with zero errors and zero warnings. Thank you for watching!"

---

## Quick Pre-Recording Checklist
- [ ] Confirm server is running: `.\venv\Scripts\streamlit.exe run app.py --server.port 8501`
- [ ] Confirm sidebar shows `Active Model: Random Forest` (`CV ROC-AUC: 0.7952`, `Test ROC-AUC: 0.7962`)
- [ ] Close unrelated browser tabs and notifications
- [ ] Reset **Decision Thresholds** back to defaults (`0.30` / `0.55`) before starting
