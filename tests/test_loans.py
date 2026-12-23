import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from loans import FEATURES, MODEL_PATH, SENSITIVE, add_features, load_data  # noqa: E402
from train import audit, reweighing  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return load_data()[0]


def test_clean_data(data):
    assert len(data) == 9795
    assert not data.isna().any().any()
    assert set(data["approved"]) == {0, 1}


def test_model_never_sees_sensitive_or_outcome_columns():
    assert not set(FEATURES) & {*SENSITIVE, "approved"}
    assert set(joblib.load(MODEL_PATH)["pipeline"].feature_names_in_) == set(FEATURES)


def test_reweighing_makes_race_and_outcome_independent(data):
    d = data.assign(w=reweighing(data))
    d = d[d.groupby("race")["approved"].transform("nunique") == 2]
    rate = (d["approved"] * d["w"]).groupby(d["race"]).sum() / d.groupby("race")["w"].sum()
    assert np.allclose(rate, data["approved"].mean())


def test_audit_finds_a_known_gap():
    d = pd.DataFrame({"race": ["White"] * 10 + ["Black or African American"] * 10 + ["Asian"] * 10,
                      "sex": ["Male", "Female"] * 15, "approved": 1})
    row = audit(d, [1] * 10 + [1] * 5 + [0] * 5 + [1] * 10)[0]
    assert row["opportunity_gap"] == pytest.approx(-0.5) and row["impact_ratio"] == pytest.approx(0.5)


@pytest.mark.parametrize("dti", [30, 70])
def test_app_matches_model(dti):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.number_input(key="dti").set_value(dti)
    at.button[0].click().run()
    assert not at.exception
    m = joblib.load(MODEL_PATH)
    row = add_features(pd.DataFrame([dict(
        loan_amount=400_000, property_value=500_000, income=150_000, loan_to_value=80.0, debt_to_income=dti,
        loan_term=360, loan_type="Conventional", loan_purpose="Home purchase", lien="First lien",
        occupancy="Main home", credit_line="No")]))
    prob = m["pipeline"].predict_proba(row[FEATURES])[0, 1]
    shown = {x.label: x.value for x in at.metric}
    assert shown["Approval score"] == f"{prob:.0%}"
    assert shown["Model result"] == ("Approve" if prob >= m["threshold"] else "Review")
