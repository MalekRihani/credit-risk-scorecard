import numpy as np
import pandas as pd
import pytest
from scorecard.woe import WoEBinner
from scorecard.metrics import gini, ks, psi


def test_woe_sign_and_iv():
    x = pd.Series([0] * 500 + [1] * 500)
    y = pd.Series([0] * 450 + [1] * 50 + [0] * 250 + [1] * 250)   # x=1 is riskier
    b = WoEBinner().fit(pd.DataFrame({"x": x.astype(str)}), y)
    w = b.woe_["x"]
    assert w["0"] > 0 > w["1"]          # WoE = ln(good share / bad share)
    assert b.iv_["x"] > 0.3


def test_missing_and_unseen_bins():
    X = pd.DataFrame({"v": [1.0, 2.0, np.nan, 4.0] * 50})
    y = pd.Series([0, 1, 1, 0] * 50)
    b = WoEBinner(n_bins=2).fit(X, y)
    assert "MISSING" in b.woe_["v"]
    out = b.transform(pd.DataFrame({"v": [np.nan, 100.0]}))
    assert out.notna().all().all()


def test_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    assert gini(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert ks(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    r = np.random.default_rng(0).normal(size=5000)
    assert psi(r, r) == pytest.approx(0.0, abs=1e-9)
    assert psi(r, r + 1.0) > 0.25
