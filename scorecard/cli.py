"""Train and validate a scorecard: python -m scorecard.cli --demo  |  --csv loans.csv --target default"""
from __future__ import annotations
import argparse
import json
from sklearn.model_selection import train_test_split
from .data import load_csv, synthetic_loans
from .model import Scorecard
from .metrics import gini, ks, psi, calibration_table


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Credit risk scorecard")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true", help="synthetic loan book (not real data)")
    src.add_argument("--csv")
    ap.add_argument("--target", default="default")
    ap.add_argument("--out", help="write a Markdown validation report")
    a = ap.parse_args(argv)
    X, y = synthetic_loans() if a.demo else load_csv(a.csv, a.target)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    sc = Scorecard().fit(Xtr, ytr)
    p_tr, p_te = sc.predict_pd(Xtr), sc.predict_pd(Xte)
    res = {"features": sc.features_, "iv": {k: round(v, 3) for k, v in sc.binner.iv_.items()},
           "gini_train": round(gini(ytr, p_tr), 3), "gini_test": round(gini(yte, p_te), 3),
           "ks_test": round(ks(yte, p_te), 3), "psi_train_vs_test": round(psi(sc.score(Xtr), sc.score(Xte)), 4)}
    print(json.dumps(res, indent=2))
    if a.out:
        lines = ["# Scorecard validation report", ""]
        if a.demo:
            lines += ["> Synthetic loan book (`--demo`), not real data.", ""]
        lines += ["| Metric | Value |", "|---|---|"] + [f"| {k} | {res[k]} |" for k in
                  ["gini_train", "gini_test", "ks_test", "psi_train_vs_test"]]
        lines += ["", "## Information Value", "", "| Feature | IV | Kept |", "|---|---|---|"]
        lines += [f"| {k} | {v} | {'yes' if k in sc.features_ else 'no'} |" for k, v in res["iv"].items()]
        lines += ["", "## Calibration (test set, deciles)", "", calibration_table(yte, p_te).to_markdown(),
                  "", "## Points table", "", sc.points_table().to_markdown(index=False)]
        open(a.out, "w").write("\n".join(lines) + "\n")
    return res


if __name__ == "__main__":
    main()
