"""Exploratory analysis: approval patterns in the cleaned loan data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from loans import FIGURES, load_data

BLUE = "#2a78d6"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    df, steps = load_data()
    print(steps)
    dti = pd.cut(df["debt_to_income"], [0, 20, 30, 36, 43, 50, 60, 100], right=False,
                 labels=["<20", "20-29", "30-35", "36-42", "43-49", "50-60", ">60"])
    income = pd.qcut(df["income"], 5, labels=["Lowest", "2", "3", "4", "Highest"])
    panels = [("Debt-to-income ratio (%)", dti), ("Income (five equal groups)", income),
              ("Loan purpose", df["loan_purpose"]), ("Lien", df["lien"])]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=True)
    for ax, (title, key) in zip(axes.flat, panels):
        rate = df.groupby(key, observed=True)["approved"].mean() * 100
        print(rate.round(1).to_dict())
        bars = ax.bar([str(i).replace(" ", "\n") for i in rate.index], rate.values, color=BLUE)
        ax.bar_label(bars, fmt="%.0f"); ax.set_title(title); ax.set_ylim(0, 105)
    for ax in axes[:, 0]:
        ax.set_ylabel("% approved")
    fig.tight_layout(); fig.savefig(FIGURES / "approval_patterns.png", dpi=130)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, col, keep in [(axes[0], "race", ["White", "Black or African American", "Asian", "Joint", "Race Not Available"]),
                          (axes[1], "sex", ["Male", "Female", "Joint", "Sex Not Available"])]:
        rate = df[df[col].isin(keep)].groupby(col)["approved"].mean().loc[keep[::-1]] * 100
        print(rate.round(1).to_dict())
        ax.bar_label(ax.barh(rate.index, rate.values, color=BLUE), fmt="%.0f")
        ax.set_title(f"Actual approval rate by {col} (%)"); ax.set_xlim(0, 105)
    fig.tight_layout(); fig.savefig(FIGURES / "approval_by_group.png", dpi=130)


if __name__ == "__main__":
    main()
