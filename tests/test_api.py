from fastapi.testclient import TestClient
from scorecard.api import app


def test_score_endpoint():
    c = TestClient(app)
    safe = c.post("/score", json={"income": 5000, "debt_ratio": 0.1, "age": 45,
                                  "late_payments_12m": 0, "tenure_years": 15, "purpose": "home"}).json()
    risky = c.post("/score", json={"income": 900, "debt_ratio": 1.0, "age": 22,
                                   "late_payments_12m": 4, "tenure_years": 0, "purpose": "business"}).json()
    assert safe["score"] > risky["score"]
    assert 0 < risky["probability_of_default"] < 1
