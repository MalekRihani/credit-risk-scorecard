"""Data loading. Use your own CSV (one row per loan, a binary target where 1 = default),
for example the public German Credit dataset. `synthetic_loans` is for the demo and tests only."""
from __future__ import annotations
import numpy as np
import pandas as pd


def load_csv(path: str, target: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    y = df.pop(target).astype(int)
    return df, y


def synthetic_loans(n: int = 5000, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Simulated loan book with a known risk structure. NOT real data."""
    rng = np.random.default_rng(seed)
    income = rng.lognormal(7.6, 0.5, n)
    debt_ratio = np.clip(rng.beta(2, 5, n) * 1.2, 0, 1.2)
    age = rng.integers(20, 70, n)
    late_12m = rng.poisson(0.4, n)
    tenure = rng.integers(0, 25, n)
    purpose = rng.choice(["car", "home", "education", "business", "other"], n, p=[.3, .25, .15, .1, .2])
    logit = (-2.2 + 2.4 * debt_ratio + 0.65 * late_12m - 0.35 * np.log(income / 2000)
             - 0.02 * (age - 40) - 0.04 * tenure
             + pd.Series(purpose).map({"car": 0, "home": -0.3, "education": 0.2, "business": 0.5, "other": 0.1}).values)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = pd.DataFrame({"income": income.round(0), "debt_ratio": debt_ratio.round(3), "age": age,
                      "late_payments_12m": late_12m, "tenure_years": tenure, "purpose": purpose})
    X.loc[rng.random(n) < 0.03, "income"] = np.nan          # some missing values
    return X, pd.Series(y, name="default")
