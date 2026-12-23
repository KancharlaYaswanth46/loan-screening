"""Shared definitions: loading, cleaning and features for the HMDA loan data."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "hmda_dc_2023.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

NUMERIC = ["log_loan_amount", "log_property_value", "log_income",
           "loan_to_value", "debt_to_income", "loan_to_income", "loan_term"]
CATEGORICAL = ["loan_type", "loan_purpose", "lien", "occupancy", "credit_line"]
FEATURES = NUMERIC + CATEGORICAL
# Used only to audit the model. They are never given to it.
SENSITIVE = ["race", "sex"]

CODES = {
    "loan_type": {1: "Conventional", 2: "FHA", 3: "VA", 4: "USDA"},
    "loan_purpose": {1: "Home purchase", 2: "Home improvement", 31: "Refinancing",
                     32: "Cash-out refinancing", 4: "Other"},
    "lien": {1: "First lien", 2: "Second lien"},
    "occupancy": {1: "Main home", 2: "Second home", 3: "Investment property"},
    "credit_line": {1: "Yes", 2: "No"},
}
RAW = {"loan_type": "loan_type", "loan_purpose": "loan_purpose", "lien": "lien_status",
       "occupancy": "occupancy_type", "credit_line": "open-end_line_of_credit"}
# HMDA publishes some debt-to-income ratios only as ranges; use a value inside each.
DTI_RANGES = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}


def add_features(df):
    """Add model features to a frame holding amounts in dollars."""
    df = df.copy()
    for col in ("loan_amount", "property_value", "income"):
        df["log_" + col] = np.log1p(df[col])
    df["loan_to_income"] = (df["loan_amount"] / df["income"]).clip(upper=20)
    df["loan_to_value"] = df["loan_to_value"].clip(upper=150)
    return df


def load_data(path=DATA_PATH):
    """Return (clean data, row counts after each step).

    Applications missing income, debt-to-income, loan-to-value, property value or
    term are left out. They are nearly always denied *because* they are incomplete,
    so a blank would reveal the outcome to the model.
    """
    raw = pd.read_csv(path, low_memory=False)
    steps = {"Approved or denied applications": len(raw)}
    raw = raw[(raw["business_or_commercial_purpose"] == 2)
              & (raw["reverse_mortgage"] == 2)
              & raw["total_units"].isin(["1", "2", "3", "4"])]
    steps["Personal loans on 1-4 unit homes"] = len(raw)

    num = lambda c: pd.to_numeric(raw[c], errors="coerce")
    df = pd.DataFrame({
        "loan_amount": num("loan_amount"),
        "property_value": num("property_value"),
        "income": num("income") * 1000,
        "loan_to_value": num("loan_to_value_ratio"),
        "debt_to_income": raw["debt_to_income_ratio"].map(DTI_RANGES)
                          .fillna(num("debt_to_income_ratio")),
        "loan_term": num("loan_term"),
        "race": raw["derived_race"], "sex": raw["derived_sex"],
        "approved": (raw["action_taken"] == 1).astype(int),
    })
    for name, col in RAW.items():
        df[name] = raw[col].map(CODES[name])
    df = df[df["income"] > 0].dropna()
    steps["Complete applications"] = len(df)
    return add_features(df).reset_index(drop=True), steps
