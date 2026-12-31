# Credit Risk Scorecard — WoE, Information Value, logistic regression and monitoring

A complete, bank-style **credit scorecard** in Python: from raw loan data to a points table a
credit officer can read, with the validation and monitoring metrics used in credit risk teams.

```
raw data ─▶ WoE binning ─▶ IV selection ─▶ logistic regression ─▶ score scaling (PDO) ─▶ points table
                                                    │
                                   validation: Gini, KS, calibration · monitoring: PSI
```

## What it does

| Step | Detail |
|---|---|
| **Binning & WoE** | quantile bins for numeric variables, categories for text, a separate bin for missing values, smoothing for empty cells, neutral WoE for unseen bins |
| **Feature selection** | Information Value per variable; variables below `min_iv` (default 0.02) are dropped |
| **Model** | logistic regression on WoE features → probability of default (PD) |
| **Scaling** | `score = offset + factor · ln(good/bad odds)`, with base score 600 at odds 50:1 and **20 points to double the odds** (configurable) |
| **Points table** | points per bin and per variable; the points of an applicant add up to their score |
| **Validation** | Gini, Kolmogorov–Smirnov, calibration by decile (predicted PD vs observed default rate) |
| **Monitoring** | Population Stability Index (PSI) between a reference and a new population |
| **Serving** | FastAPI `POST /score` → PD and score |

## Quick start

```bash
pip install -r requirements.txt
python -m scorecard.cli --demo --out examples/demo_report.md      # synthetic loan book
python -m scorecard.cli --csv loans.csv --target default            # your data (1 = default)
uvicorn scorecard.api:app --reload
```

Example report on synthetic data: [`examples/demo_report.md`](examples/demo_report.md)
(test Gini 0.35, KS 0.28, PSI train/test 0.004; the weak `income` variable is dropped by the IV rule).

Real data: any table with one row per loan and a binary default flag works, for example the public
*German Credit* dataset (UCI).

## Tests

```bash
pytest -q   # 8 tests: WoE sign and IV, missing/unseen bins, Gini/KS/PSI on known cases,
            # discrimination, score direction and PDO, points table adds up to the score, API
```

CI runs them on every push (GitHub Actions).

## Limits

- Quantile binning only; no monotonic bin merging or manual coarse classing yet.
- No reject inference and no regulatory (IRB / IFRS 9) calibration — this is a learning and portfolio project.
- The synthetic generator exists only for the demo and the tests.

## Note

Built with the help of AI coding tools. MIT licence.
