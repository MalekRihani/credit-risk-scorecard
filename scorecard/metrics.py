"""Validation and monitoring metrics used in credit risk."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score


def gini(y, p) -> float:
    return float(2 * roc_auc_score(y, p) - 1)


def ks(y, p) -> float:
    """Kolmogorov-Smirnov: max distance between the score distributions of bads and goods."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    y = y[order]
    cum_bad = np.cumsum(y) / y.sum()
    cum_good = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(cum_bad - cum_good)))


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index between a reference and a new score distribution.
    Rule of thumb: < 0.1 stable, 0.1-0.25 watch, > 0.25 significant shift."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def calibration_table(y, p, bins: int = 10):
    """Mean predicted PD vs observed default rate per decile."""
    import pandas as pd
    df = pd.DataFrame({"y": y, "p": p})
    df["bucket"] = pd.qcut(df["p"], bins, labels=False, duplicates="drop")
    return df.groupby("bucket").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).round(4)
