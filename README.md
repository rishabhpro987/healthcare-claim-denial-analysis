# Healthcare Claim Denial & A/R Analysis

**Business question:** where is money being lost to claim denials, and which claims should the team work first?

![Dashboard](outputs/dashboard.png)

## What it does
- Cleans a raw claims export (duplicates, inconsistent payer names, missing departments, invalid amounts)
- Tracks denial rate, appeal success, net collection rate, days in A/R and A/R aging
- Builds a priority worklist of open denials ranked by expected recovery
- Cross-checks pandas results with SQL (SQLite, including a window function)

**Tools:** Python, Pandas, NumPy, Matplotlib, SQL

## Findings (synthetic data)
- Denial rate is 11.4%, worth $2.21M in expected reimbursement; $537K was recovered on appeal.
- Eligibility, prior authorization and coding errors make up about 60% of denied value.
- Commercial C has the highest denial rate (15.4%) and Medicare the lowest (8.5%).
- The top 100 of 203 open denials hold about 93% of the expected recovery, so they should be worked first.

## Run it
```bash
pip install -r requirements.txt
python generate_data.py
python analysis.py
```
Results are saved in `outputs/`.

## Assumptions and limits
- All data is synthetic, created by `generate_data.py`. No real patient, payer or employer data is used.
- The findings show the method, not real-world performance.
- A 120-day appeal window is assumed for every payer; real limits differ.
- Paid and overturned claims are assumed to be paid at the full allowed amount.
