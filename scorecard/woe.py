"""Weight of Evidence binning and Information Value."""
from __future__ import annotations
import numpy as np
import pandas as pd

EPS = 0.5  # additive smoothing so empty cells do not give infinite WoE


class WoEBinner:
    """Quantile bins for numeric columns, categories for text columns; missing values get their own bin."""

    def __init__(self, n_bins: int = 5):
        self.n_bins = n_bins
        self.edges_: dict[str, np.ndarray] = {}
        self.woe_: dict[str, dict] = {}
        self.iv_: dict[str, float] = {}

    def _bin(self, col: str, s: pd.Series) -> pd.Series:
        if col in self.edges_:
            b = pd.cut(s, self.edges_[col], include_lowest=True).astype(str)
        else:
            b = s.astype(str)
        return b.where(s.notna(), "MISSING")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoEBinner":
        for col in X.columns:
            s = X[col]
            if pd.api.types.is_numeric_dtype(s):
                q = np.unique(np.nanquantile(s, np.linspace(0, 1, self.n_bins + 1)))
                q[0], q[-1] = -np.inf, np.inf
                self.edges_[col] = q
            b = self._bin(col, s)
            tab = pd.crosstab(b, y)
            bad = tab.get(1, 0) + EPS
            good = tab.get(0, 0) + EPS
            dist_bad, dist_good = bad / bad.sum(), good / good.sum()
            woe = np.log(dist_good / dist_bad)
            self.woe_[col] = woe.to_dict()
            self.iv_[col] = float(((dist_good - dist_bad) * woe).sum())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in self.woe_:
            out[col] = self._bin(col, X[col]).map(self.woe_[col]).fillna(0.0)   # unseen bin -> neutral
        return pd.DataFrame(out, index=X.index)

    def table(self, col: str) -> pd.DataFrame:
        return pd.DataFrame({"bin": list(self.woe_[col]), "woe": list(self.woe_[col].values())})
