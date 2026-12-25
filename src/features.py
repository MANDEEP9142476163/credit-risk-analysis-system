"""Canonical schema, target mapping, and UCI Statlog (German Credit) label definitions.

All attribute descriptions and code mappings are sourced directly from the official
UCI Machine Learning Repository dataset metadata (ID 144: Statlog German Credit Data).
"""

from __future__ import annotations

import pandas as pd

# Target definition: original UCI class 1 = Good, 2 = Bad.
# Per project specification, Bad Credit is treated as the positive / high-risk class (1).
RAW_TARGET_COL: str = "class"
TARGET_COL: str = "credit_risk"
TARGET_MAPPING: dict[int, int] = {
    1: 0,  # Good Credit -> Low Risk (negative class)
    2: 1,  # Bad Credit  -> High Risk (positive class)
}
TARGET_LABELS: dict[int, str] = {
    0: "Good Credit (Low Risk)",
    1: "Bad Credit (High Risk)",
}
TARGET_SHORT_LABELS: dict[int, str] = {
    0: "Good Credit",
    1: "Bad Credit",
}

# Official UCI Statlog cost matrix:
# Actual Bad (1) predicted Good (0) costs 5x more than Actual Good (0) predicted Bad (1).
COST_FALSE_NEGATIVE: int = 5
COST_FALSE_POSITIVE: int = 1

# Raw UCI attribute names -> clean snake_case feature names
RAW_TO_CLEAN_COLUMNS: dict[str, str] = {
    "Attribute1": "checking_status",
    "Attribute2": "duration_months",
    "Attribute3": "credit_history",
    "Attribute4": "purpose",
    "Attribute5": "credit_amount",
    "Attribute6": "savings_status",
    "Attribute7": "employment_duration",
    "Attribute8": "installment_rate_pct",
    "Attribute9": "personal_status_sex",
    "Attribute10": "other_parties",
    "Attribute11": "residence_since_years",
    "Attribute12": "property_magnitude",
    "Attribute13": "age_years",
    "Attribute14": "other_payment_plans",
    "Attribute15": "housing",
    "Attribute16": "existing_credits_count",
    "Attribute17": "job",
    "Attribute18": "num_dependents",
    "Attribute19": "own_telephone",
    "Attribute20": "foreign_worker",
    "class": TARGET_COL,
}

CLEAN_TO_RAW_COLUMNS: dict[str, str] = {v: k for k, v in RAW_TO_CLEAN_COLUMNS.items()}

NUMERICAL_FEATURES: list[str] = [
    "duration_months",
    "credit_amount",
    "installment_rate_pct",
    "residence_since_years",
    "age_years",
    "existing_credits_count",
    "num_dependents",
]

CATEGORICAL_FEATURES: list[str] = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment_duration",
    "personal_status_sex",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
]

ALL_FEATURES: list[str] = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment_duration",
    "installment_rate_pct",
    "personal_status_sex",
    "other_parties",
    "residence_since_years",
    "property_magnitude",
    "age_years",
    "other_payment_plans",
    "housing",
    "existing_credits_count",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
]

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "checking_status": "Checking Account Status",
    "duration_months": "Loan Duration (Months)",
    "credit_history": "Credit History",
    "purpose": "Purpose of Credit",
    "credit_amount": "Credit Amount (DM)",
    "savings_status": "Savings Account / Bonds",
    "employment_duration": "Present Employment Duration",
    "installment_rate_pct": "Installment Rate (% Disposable Income)",
    "personal_status_sex": "Personal Status & Sex",
    "other_parties": "Other Debtors / Guarantors",
    "residence_since_years": "Present Residence Since (1–4 Scale)",
    "property_magnitude": "Property Type",
    "age_years": "Age (Years)",
    "other_payment_plans": "Other Installment Plans",
    "housing": "Housing Category",
    "existing_credits_count": "Existing Credits at This Bank",
    "job": "Job / Skill Level",
    "num_dependents": "People Liable for Maintenance",
    "own_telephone": "Registered Telephone",
    "foreign_worker": "Foreign Worker",
    TARGET_COL: "Credit Risk (1 = Bad / High Risk)",
}

# Exact human-readable mappings from UCI ID 144 variable_info
CATEGORY_CODE_LABELS: dict[str, dict[str, str]] = {
    "checking_status": {
        "A11": "< 0 DM",
        "A12": "0 to < 200 DM",
        "A13": ">= 200 DM / Salary Assignment",
        "A14": "No Checking Account",
    },
    "credit_history": {
        "A30": "No Credits / All Paid Duly",
        "A31": "All Credits at Bank Paid Duly",
        "A32": "Existing Credits Paid Duly",
        "A33": "Past Payment Delay",
        "A34": "Critical Account / Other Credits",
    },
    "purpose": {
        "A40": "Car (New)",
        "A41": "Car (Used)",
        "A42": "Furniture / Equipment",
        "A43": "Radio / Television",
        "A44": "Domestic Appliances",
        "A45": "Repairs",
        "A46": "Education",
        "A47": "Vacation",
        "A48": "Retraining",
        "A49": "Business",
        "A410": "Others",
    },
    "savings_status": {
        "A61": "< 100 DM",
        "A62": "100 to < 500 DM",
        "A63": "500 to < 1000 DM",
        "A64": ">= 1000 DM",
        "A65": "Unknown / No Savings",
    },
    "employment_duration": {
        "A71": "Unemployed",
        "A72": "< 1 Year",
        "A73": "1 to < 4 Years",
        "A74": "4 to < 7 Years",
        "A75": ">= 7 Years",
    },
    "personal_status_sex": {
        "A91": "Male: Divorced/Separated",
        "A92": "Female: Divorced/Separated/Married",
        "A93": "Male: Single",
        "A94": "Male: Married/Widowed",
        "A95": "Female: Single",
    },
    "other_parties": {
        "A101": "None",
        "A102": "Co-Applicant",
        "A103": "Guarantor",
    },
    "property_magnitude": {
        "A121": "Real Estate",
        "A122": "Building Society / Life Insurance",
        "A123": "Car or Other",
        "A124": "Unknown / No Property",
    },
    "other_payment_plans": {
        "A141": "Bank",
        "A142": "Stores",
        "A143": "None",
    },
    "housing": {
        "A151": "Rent",
        "A152": "Own",
        "A153": "For Free",
    },
    "job": {
        "A171": "Unemployed / Unskilled Non-Resident",
        "A172": "Unskilled Resident",
        "A173": "Skilled Employee / Official",
        "A174": "Management / Self-Employed / Highly Qualified",
    },
    "own_telephone": {
        "A191": "None",
        "A192": "Yes (Customer's Name)",
    },
    "foreign_worker": {
        "A201": "Yes",
        "A202": "No",
    },
}

# Logical ordering for ordinal categorical features in EDA plots
CATEGORY_DISPLAY_ORDER: dict[str, list[str]] = {
    "checking_status": [
        "< 0 DM",
        "0 to < 200 DM",
        ">= 200 DM / Salary Assignment",
        "No Checking Account",
    ],
    "savings_status": [
        "< 100 DM",
        "100 to < 500 DM",
        "500 to < 1000 DM",
        ">= 1000 DM",
        "Unknown / No Savings",
    ],
    "employment_duration": [
        "Unemployed",
        "< 1 Year",
        "1 to < 4 Years",
        "4 to < 7 Years",
        ">= 7 Years",
    ],
    "housing": [
        "Rent",
        "Own",
        "For Free",
    ],
}


def decode_categorical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with UCI categorical codes mapped to readable labels."""
    decoded = df.copy()
    for col, mapping in CATEGORY_CODE_LABELS.items():
        if col in decoded.columns:
            decoded[col] = decoded[col].astype("object").map(lambda v, m=mapping: m.get(v, v))
    if TARGET_COL in decoded.columns:
        decoded["credit_risk_label"] = decoded[TARGET_COL].map(TARGET_SHORT_LABELS)
    return decoded
