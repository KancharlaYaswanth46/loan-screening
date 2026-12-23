"""Streamlit app: estimate a home loan decision and inspect the model's fairness."""
import json

import joblib
import pandas as pd
import streamlit as st

from loans import CODES, FEATURES, FIGURES, MODEL_PATH, REPORTS, add_features, load_data

st.set_page_config(page_title="Loan Screening", layout="wide")


@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_data():
    return load_data()[0]


model, report = get_model(), json.loads((REPORTS / "metrics.json").read_text())
fair = report["fairness"]
gap = fair["original"]["audit"][0]

st.title("Loan Screening")
st.caption("Student project trained on real 2023 home loan decisions in Washington DC (public HMDA data). "
           "Not for real lending decisions: the audit found a large racial gap, shown under Fairness.")
screen, models, fairness, data = st.tabs(["Screen a loan", "Model comparison", "Fairness", "Data"])

with screen:
    with st.form("loan"):
        a, b, c = st.columns(3)
        amount = a.number_input("Loan amount ($)", 5_000, 5_000_000, 400_000, 5_000, key="amount")
        value = a.number_input("Property value ($)", 20_000, 10_000_000, 500_000, 5_000, key="value")
        income = a.number_input("Yearly income ($)", 5_000, 5_000_000, 150_000, 5_000, key="income")
        dti = b.number_input("Debt-to-income ratio (%)", 5, 80, 38, 1, key="dti",
                             help="Monthly debt payments, including this loan, as a share of monthly income")
        term = b.number_input("Loan term (months)", 12, 480, 360, 12, key="term")
        purpose = b.selectbox("Loan purpose", list(CODES["loan_purpose"].values()), key="purpose")
        kind = c.selectbox("Loan type", ["Conventional", "FHA", "VA"], key="kind")
        lien = c.selectbox("Lien", list(CODES["lien"].values()), key="lien")
        occupancy = c.selectbox("Property use", list(CODES["occupancy"].values()), key="occupancy")
        line = c.selectbox("Line of credit", ["No", "Yes"], key="line")
        submitted = st.form_submit_button("Screen", type="primary")
    if submitted:
        row = add_features(pd.DataFrame([{
            "loan_amount": amount, "property_value": value, "income": income,
            "loan_to_value": 100 * amount / value, "debt_to_income": dti, "loan_term": term,
            "loan_type": kind, "loan_purpose": purpose, "lien": lien, "occupancy": occupancy,
            "credit_line": line}]))
        prob = float(model["pipeline"].predict_proba(row[FEATURES])[0, 1])
        left, right = st.columns(2)
        left.metric("Model result", "Approve" if prob >= model["threshold"] else "Review")
        right.metric("Approval score", f"{prob:.0%}")
        st.progress(prob)
        st.caption(f"Loan-to-value: {100 * amount / value:.0f}%. Scores of {model['threshold']:.0%} or more "
                   "count as Approve. Most real applications are approved, so the cut-off is set high "
                   "to catch likely denials. The model cannot see credit scores: HMDA does not publish them.")

with models:
    st.write(f"**{report['selected']}** had the best cross-validated ROC AUC on {report['n_train']:,} training "
             f"applications. The other {report['n_test']:,} were held out for the final test.")
    st.dataframe(pd.DataFrame({n: {
        "CV ROC AUC": m["cv_auc"], "Test ROC AUC": m["test"]["roc_auc"], "Test accuracy": m["test"]["accuracy"],
        "Balanced accuracy": m["test"]["balanced_accuracy"], "Denials found": m["test"]["denied_found"],
        "Approvals found": m["test"]["approved_found"]} for n, m in report["models"].items()}).T.style.format("{:.1%}"))
    st.caption(f"Approving everyone would score {report['approval_rate']:.0%} accuracy but find no denials, "
               "so balanced accuracy is the fairer measure.")
    st.image(str(FIGURES / "importance.png"), width=750)

with fairness:
    st.subheader(f"Among applicants the lender approved, the model approves Black applicants "
                 f"{abs(gap['opportunity_gap']) * 100:.0f} points less often than White applicants")
    st.write("The model never sees race or sex. A gap can still appear because the features it does see, such "
             "as debt-to-income ratio and loan purpose, differ between groups.")
    for name, title in [("original", "Original model"), ("reweighed", "After mitigation (reweighing)")]:
        s = fair[name]["scores"]
        st.markdown(f"**{title}:** ROC AUC {s['roc_auc']:.3f}, balanced accuracy {s['balanced_accuracy']:.1%}")
        st.dataframe(pd.DataFrame([{
            "Groups": f"{r['group'].replace('Black or African American', 'Black')} vs {r['reference']}",
            "Actually approved": f"{r['actual_rate_group']:.0%} vs {r['actual_rate_reference']:.0%}",
            "Model approves": f"{r['model_rate_group']:.0%} vs {r['model_rate_reference']:.0%}",
            "Ratio": f"{r['impact_ratio']:.2f}",
            "Gap (points)": f"{r['opportunity_gap'] * 100:+.0f}",
            "95% interval": f"{r['gap_low'] * 100:+.0f} to {r['gap_high'] * 100:+.0f}"}
            for r in fair[name]["audit"]]), hide_index=True)
    st.caption("Ratio compares how often the model approves each group. Gap looks only at applicants the "
               "lender approved, and is the difference in how often the model approves them too.")
    st.write("Reweighing gives more weight to under-represented combinations of race and outcome in training. "
             "It narrowed the gap only slightly, so this model should not make lending decisions.")
    st.caption("A ratio below 0.80 is a common warning sign, known as the four-fifths rule. The gap does not prove "
               "that lenders discriminated: credit scores and other factors are missing from the data.")

with data:
    for col, (label, n) in zip(st.columns(3), report["steps"].items()):
        col.metric(label, f"{n:,}")
    st.image(str(FIGURES / "approval_patterns.png"))
    st.image(str(FIGURES / "approval_by_group.png"))
    st.dataframe(get_data().drop(columns=[c for c in FEATURES if c.startswith("log_")]).head(200))
