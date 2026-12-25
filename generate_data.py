"""Create a synthetic US healthcare claims file. No real patient data is used."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 10_000
SNAPSHOT = pd.Timestamp("2026-11-30")

# payer: (share of claims, paid share of billed, avg response days, denial chance)
PAYERS = {
    "Medicare": (0.30, 0.45, 16, 0.08),
    "Medicaid": (0.20, 0.36, 30, 0.14),
    "Commercial A": (0.22, 0.62, 24, 0.09),
    "Commercial B": (0.17, 0.58, 32, 0.12),
    "Commercial C": (0.11, 0.55, 38, 0.17),
}
# department: (share of claims, typical bill in $, its most common denial reason)
DEPARTMENTS = {
    "Emergency": (0.24, 2200, "Eligibility / coverage"),
    "Radiology": (0.20, 1200, "Prior authorization"),
    "Surgery": (0.13, 14000, "Prior authorization"),
    "Cardiology": (0.12, 5200, "Medical necessity"),
    "Orthopedics": (0.11, 7800, "Coding error"),
    "Laboratory": (0.20, 300, "Missing information"),
}
# denial reason: (base share, chance an appeal succeeds)
REASONS = {
    "Eligibility / coverage": (0.24, 0.45),
    "Prior authorization": (0.20, 0.35),
    "Coding error": (0.18, 0.65),
    "Missing information": (0.18, 0.75),
    "Medical necessity": (0.13, 0.40),
    "Duplicate claim": (0.07, 0.10),
}

payer = rng.choice(list(PAYERS), N, p=[v[0] for v in PAYERS.values()])
dept = rng.choice(list(DEPARTMENTS), N, p=[v[0] for v in DEPARTMENTS.values()])

service = pd.Series(pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 334, N), unit="D"))
lag = rng.poisson(5, N) + 1
late = rng.random(N) < 0.02
lag[late] = rng.integers(95, 150, late.sum())
submitted = (service + pd.to_timedelta(lag, unit="D")).clip(upper=SNAPSHOT)
late = (submitted - service).dt.days > 90

billed = np.array([rng.lognormal(np.log(DEPARTMENTS[d][1]), 0.45) for d in dept]).round(2)
allowed = (billed * np.array([PAYERS[p][1] for p in payer])).round(2)

response = rng.poisson([PAYERS[p][2] for p in payer])
decided = submitted + pd.to_timedelta(response, unit="D")
pending = (decided > SNAPSHOT) | (rng.random(N) < 0.02)
chance = np.where(late, 0.8, [PAYERS[p][3] for p in payer])
denied = ~pending & (rng.random(N) < chance)

status = np.where(pending, "Pending", np.where(denied, "Denied", "Paid"))
reason = np.full(N, None, dtype=object)
appeal = np.full(N, None, dtype=object)
paid = np.where(status == "Paid", allowed, 0.0)

for i in np.flatnonzero(denied):
    if late.iloc[i]:
        reason[i], success = "Timely filing", 0.08
    else:
        mix = np.array([v[0] for v in REASONS.values()])
        mix[list(REASONS).index(DEPARTMENTS[dept[i]][2])] += 0.25
        reason[i] = rng.choice(list(REASONS), p=mix / mix.sum())
        success = REASONS[reason[i]][1]
    if rng.random() < 0.55:
        won = rng.random() < success
        appeal[i] = "Overturned" if won else "Upheld"
        paid[i] = allowed[i] if won else 0.0
    else:
        appeal[i] = "Not appealed"

df = pd.DataFrame({
    "claim_id": [f"CLM{i:06d}" for i in range(1, N + 1)],
    "service_date": service,
    "submission_date": submitted,
    "adjudication_date": decided.where(~pending),
    "payer": payer,
    "department": dept,
    "billed_amount": billed,
    "allowed_amount": allowed,
    "paid_amount": paid,
    "claim_status": status,
    "denial_reason": reason,
    "appeal_status": appeal,
})

# Add the kind of mess real exports have, so the cleaning step has work to do
messy = rng.choice(N, 300, replace=False)
df.loc[messy, "payer"] = "  " + df.loc[messy, "payer"].str.upper() + " "
df.loc[rng.choice(N, 100, replace=False), "department"] = None
df.loc[rng.choice(N, 30, replace=False), "billed_amount"] *= -1
df = pd.concat([df, df.sample(150, random_state=1)], ignore_index=True)

path = Path(__file__).parent / "data" / "claims_raw.csv"
path.parent.mkdir(exist_ok=True)
df.to_csv(path, index=False)
print(f"Saved {len(df):,} rows to {path.name}")
