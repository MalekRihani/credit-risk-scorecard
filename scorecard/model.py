"""Scorecard model: IV-based selection, logistic regression on WoE, points scaling."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from .woe import WoEBinner


@dataclass
class Scorecard:
    min_iv: float = 0.02          # drop features with weak predictive power
    base_score: float = 600.0     # score at base_odds
    base_odds: float = 50.0       # good:bad odds at base_score
    pdo: float = 20.0             # points to double the odds
    n_bins: int = 5
    binner: WoEBinner = field(init=False)
    features_: list[str] = field(init=False, default_factory=list)
    lr: LogisticRegression = field(init=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Scorecard":
        self.binner = WoEBinner(self.n_bins).fit(X, y)
        self.features_ = [c for c, iv in self.binner.iv_.items() if iv >= self.min_iv]
        if not self.features_:
            raise ValueError("No feature passes the IV threshold")
        W = self.binner.transform(X)[self.features_]
        # WoE is log(good/bad), so the coefficients on P(default) should be negative
        self.lr = LogisticRegression(C=1.0, max_iter=1000).fit(W, y)
        return self

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        W = self.binner.transform(X)[self.features_]
        return self.lr.predict_proba(W)[:, 1]

    @property
    def _factor(self) -> float:
        return self.pdo / np.log(2)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Higher score = lower risk. score = offset + factor * ln(good/bad odds)."""
        p = np.clip(self.predict_pd(X), 1e-6, 1 - 1e-6)
        offset = self.base_score - self._factor * np.log(self.base_odds)
        return offset + self._factor * np.log((1 - p) / p)

    def points_table(self) -> pd.DataFrame:
        """Points per bin, so the score can be read like a classic bank scorecard."""
        n = len(self.features_)
        offset = self.base_score - self._factor * np.log(self.base_odds)
        rows = []
        for coef, col in zip(self.lr.coef_[0], self.features_):
            for b, w in self.binner.woe_[col].items():
                pts = -(coef * w + self.lr.intercept_[0] / n) * self._factor + offset / n
                rows.append({"feature": col, "bin": b, "woe": round(w, 3), "points": round(pts, 1)})
        return pd.DataFrame(rows)
