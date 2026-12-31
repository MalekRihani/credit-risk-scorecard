import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from scorecard.data import synthetic_loans
from scorecard.model import Scorecard
from scorecard.metrics import gini


@pytest.fixture(scope="module")
def fitted():
    X, y = synthetic_loans(4000, seed=1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    return Scorecard().fit(Xtr, ytr), Xte, yte


def test_discrimination(fitted):
    sc, Xte, yte = fitted
    assert gini(yte, sc.predict_pd(Xte)) > 0.3


def test_score_direction_and_pdo(fitted):
    sc, Xte, _ = fitted
    p, s = sc.predict_pd(Xte), sc.score(Xte)
    assert np.corrcoef(p, s)[0, 1] < -0.9          # riskier -> lower score
    # doubling the good:bad odds adds exactly `pdo` points
    odds = (1 - p) / p
    assert np.allclose(np.diff(s[:2]), sc.pdo * np.log2(odds[1] / odds[0]))


def test_points_table_adds_up_to_score(fitted):
    sc, Xte, _ = fitted
    row = Xte.iloc[[0]]
    pts = sc.points_table()
    total = 0.0
    for f in sc.features_:
        b = sc.binner._bin(f, row[f]).iloc[0]
        total += pts[(pts.feature == f) & (pts.bin == b)].points.iloc[0]
    assert total == pytest.approx(sc.score(row)[0], abs=0.5)   # rounding of each line


def test_weak_feature_dropped():
    X, y = synthetic_loans(3000, seed=2)
    X["noise"] = np.random.default_rng(0).normal(size=len(X))
    sc = Scorecard(min_iv=0.02).fit(X, y)
    assert "noise" not in sc.features_
