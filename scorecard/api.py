"""FastAPI scoring service. Trains on the demo book at start-up; replace with your own model."""
from __future__ import annotations
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from .data import synthetic_loans
from .model import Scorecard

app = FastAPI(title="Credit Scorecard")
_model = Scorecard().fit(*synthetic_loans())


class Applicant(BaseModel):
    income: float | None = None
    debt_ratio: float
    age: int
    late_payments_12m: int
    tenure_years: int
    purpose: str


@app.post("/score")
def score(a: Applicant):
    X = pd.DataFrame([a.model_dump()])
    pd_ = float(_model.predict_pd(X)[0])
    return {"probability_of_default": round(pd_, 4), "score": round(float(_model.score(X)[0]), 1)}
