# Loan Screening Application

**Live app:** https://loan-screening-hmda.streamlit.app

Predicts whether a home loan application is approved, using real 2023 decisions from
Washington DC, and audits the model for racial and gender bias. Includes a Streamlit app.

Student project. It must not be used for lending decisions: the audit below shows why.

## Results

| Model | CV ROC AUC | Test ROC AUC | Balanced accuracy | Denials found | Approvals found |
|---|---|---|---|---|---|
| Logistic Regression | 0.834 | 0.834 | 75.5% | 79.3% | 71.6% |
| **Random Forest (selected)** | 0.873 | 0.865 | 79.4% | 76.8% | 82.1% |
| XGBoost | 0.873 | 0.871 | 78.8% | 80.8% | 76.8% |

Random Forest and XGBoost are effectively tied. Approving everyone would score 78%
accuracy, so balanced accuracy is reported. Debt-to-income ratio matters most: 88% of
applications between 36% and 42% were approved, and 8% above 60%.

## Fairness audit

The model never sees race or sex. Even so, among test applicants the lender approved,
it approves Black applicants 23 points less often than White applicants (95% CI 17 to 28).
Reweighing the training data narrowed that to 19 points (95% CI 14 to 24), with almost no
change in accuracy. The gap for women compared with men was 6 points (95% CI 0 to 11),
and 4 points after reweighing.

Removing sensitive columns is not enough, because other features differ between groups.
The gap does not prove lenders discriminated: the public data has no credit scores.

## Data

[HMDA](https://ffiec.cfpb.gov/data-browser/), the public record of US mortgage
applications: Washington DC, 2023, approved or denied. 11,610 applications, of which
9,795 remain after keeping personal loans on 1-4 unit homes with complete information.

**Avoiding leakage:** interest rate, fees and denial reason are left out because they are
only known after the decision. Incomplete applications are left out too: when debt-to-income
was missing only 10% were approved, so a blank would give away the answer.

## Method

Stratified 80/20 split. Models tuned with 5-fold cross-validation, and the decision
threshold chosen on out-of-fold training predictions. The test set is used only for final
scores and the audit. Gap intervals come from 1,000 bootstrap samples.

## Run it

Needs Python 3.12:

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m streamlit run app.py

To rebuild: run `eda.py`, `train.py`, then `-m pytest`.
