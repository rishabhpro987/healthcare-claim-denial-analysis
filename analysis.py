"""Healthcare claim denial and A/R analysis. Run generate_data.py first."""
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
SNAPSHOT = pd.Timestamp("2026-11-30")
APPEAL_WINDOW_DAYS = 120  # assumption: real limits differ by payer
NAVY, TEAL = "#14284B", "#0F8B8D"


def load_and_clean(path):
    df = pd.read_csv(path, parse_dates=["service_date", "submission_date", "adjudication_date"])
    rows = len(df)
    df = df.drop_duplicates(subset="claim_id")
    duplicates = rows - len(df)
    invalid = (df["billed_amount"] <= 0).sum()
    df = df[df["billed_amount"] > 0].copy()
    df["payer"] = df["payer"].str.strip().str.title()
    df["department"] = df["department"].fillna("Unknown")
    print(f"Cleaning: removed {duplicates} duplicates and {invalid} invalid amounts, {len(df):,} claims left")
    return df


def open_claims(df):
    """Money still to be collected: pending claims and denials nobody has appealed."""
    return df[(df["claim_status"] == "Pending") | (df["appeal_status"] == "Not appealed")]


def denial_rate(done, by):
    return done["claim_status"].eq("Denied").groupby(by).mean() * 100


def kpis(df):
    done = df[df["claim_status"] != "Pending"]
    denied = done[done["claim_status"] == "Denied"]
    appealed = denied[denied["appeal_status"] != "Not appealed"]
    last_90 = df[df["service_date"] > SNAPSHOT - pd.Timedelta(days=90)]
    return {
        "Claims analysed": len(df),
        "Denial rate %": len(denied) / len(done) * 100,
        "Denied value $": denied["allowed_amount"].sum(),
        "Recovered on appeal $": denied["paid_amount"].sum(),
        "Appeal success %": appealed["appeal_status"].eq("Overturned").mean() * 100,
        "Net collection rate %": done["paid_amount"].sum() / done["allowed_amount"].sum() * 100,
        "Avg payer response (days)": (done["adjudication_date"] - done["submission_date"]).dt.days.mean(),
        "Days in A/R": open_claims(df)["billed_amount"].sum() / (last_90["billed_amount"].sum() / 90),
    }


def ar_aging(df):
    work = open_claims(df)
    age = (SNAPSHOT - work["service_date"]).dt.days
    buckets = pd.cut(age, [-1, 30, 60, 90, 120, np.inf], labels=["0-30", "31-60", "61-90", "91-120", "120+"])
    return work.groupby(buckets, observed=False)["billed_amount"].sum()


def priority_worklist(df):
    """Open denials still inside the appeal window, ranked by expected recovery."""
    denied = df[df["claim_status"] == "Denied"]
    appealed = denied[denied["appeal_status"] != "Not appealed"]
    success = appealed["appeal_status"].eq("Overturned").groupby(appealed["denial_reason"]).mean()

    work = denied[denied["appeal_status"] == "Not appealed"].copy()
    work["days_left"] = APPEAL_WINDOW_DAYS - (SNAPSHOT - work["adjudication_date"]).dt.days
    work = work[work["days_left"] > 0]
    work["expected_recovery"] = (work["allowed_amount"] * work["denial_reason"].map(success)).round(2)
    columns = ["claim_id", "payer", "department", "denial_reason", "allowed_amount",
               "expected_recovery", "days_left"]
    return work.sort_values("expected_recovery", ascending=False)[columns]


def sql_check(df):
    """Re-do key numbers in SQL to confirm the pandas results."""
    con = sqlite3.connect(":memory:")
    df.to_sql("claims", con, index=False)
    by_payer = pd.read_sql("""
        SELECT payer, 100.0 * SUM(claim_status = 'Denied') / COUNT(*) AS denial_rate
        FROM claims
        WHERE claim_status != 'Pending'
        GROUP BY payer
        ORDER BY payer
    """, con)
    top_reason = pd.read_sql("""
        WITH totals AS (
            SELECT department, denial_reason, SUM(allowed_amount) AS denied_value
            FROM claims
            WHERE claim_status = 'Denied'
            GROUP BY department, denial_reason
        ), ranked AS (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY department ORDER BY denied_value DESC) AS rn
            FROM totals
        )
        SELECT department, denial_reason, ROUND(denied_value) AS denied_value
        FROM ranked
        WHERE rn = 1
        ORDER BY denied_value DESC
    """, con)
    con.close()

    done = df[df["claim_status"] != "Pending"]
    expected = denial_rate(done, done["payer"]).sort_index()
    assert np.allclose(by_payer["denial_rate"], expected), "SQL and pandas disagree"
    return top_reason


def dashboard(df, k, aging):
    done = df[df["claim_status"] != "Pending"]
    denied = done[done["claim_status"] == "Denied"]
    money = FuncFormatter(lambda v, _: f"${v / 1000:,.0f}K")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.subplots_adjust(top=0.78, bottom=0.07, left=0.15, right=0.97, hspace=0.35, wspace=0.3)
    fig.suptitle("Claim Denial Dashboard (synthetic data)", fontsize=18, fontweight="bold", color=NAVY)
    tiles = [("Denial rate", f"{k['Denial rate %']:.1f}%"),
             ("Denied value", f"${k['Denied value $'] / 1e6:.2f}M"),
             ("Net collection rate", f"{k['Net collection rate %']:.1f}%"),
             ("Days in A/R", f"{k['Days in A/R']:.0f}")]
    for i, (label, value) in enumerate(tiles):
        x = 0.17 + i * 0.24
        fig.text(x, 0.87, value, fontsize=24, fontweight="bold", color=TEAL, ha="center")
        fig.text(x, 0.84, label, fontsize=11, color="#555555", ha="center")

    ax = axes[0, 0]
    denied.groupby("denial_reason")["allowed_amount"].sum().sort_values().plot.barh(ax=ax, color=NAVY)
    ax.set(title="Denied value by reason", ylabel="")
    ax.xaxis.set_major_formatter(money)

    ax = axes[0, 1]
    denial_rate(done, done["payer"]).sort_values(ascending=False).plot.bar(ax=ax, color=TEAL, rot=0)
    ax.set(title="Denial rate by payer (%)", xlabel="")
    ax.tick_params(axis="x", labelsize=8)

    # Skip recent months where many claims are still pending: their rate is not reliable yet
    month = df["service_date"].dt.to_period("M")
    decided_share = df["claim_status"].ne("Pending").groupby(month).mean()
    mature = decided_share[decided_share >= 0.9].index
    trend = denial_rate(done, done["service_date"].dt.to_period("M")).loc[mature]
    ax = axes[1, 0]
    ax.plot([m.strftime("%b") for m in trend.index], trend.values, marker="o", color=NAVY)
    ax.set(title="Monthly denial rate (%)", ylim=(0, trend.max() * 1.3))

    ax = axes[1, 1]
    aging.plot.bar(ax=ax, color=TEAL, rot=0)
    ax.set(title="Open A/R by claim age (days)", xlabel="")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1e6:.1f}M"))

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "dashboard.png", dpi=150)


def main():
    OUT.mkdir(exist_ok=True)
    df = load_and_clean(ROOT / "data" / "claims_raw.csv")
    k = kpis(df)
    worklist = priority_worklist(df)
    top_reason = sql_check(df)

    pd.Series(k).round(2).to_csv(OUT / "kpi_summary.csv", header=["value"], index_label="kpi")
    worklist.to_csv(OUT / "priority_worklist.csv", index=False)
    dashboard(df, k, ar_aging(df))

    print("\nKPIs")
    for name, value in k.items():
        print(f"  {name:<28}{value:>14,.1f}")
    print("\nTop denial reason by department (SQL)")
    print(top_reason.to_string(index=False))
    print(f"\n{len(worklist)} open denials to work, expected recovery ${worklist['expected_recovery'].sum():,.0f}")


if __name__ == "__main__":
    main()
