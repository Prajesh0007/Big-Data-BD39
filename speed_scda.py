"""SCDA-III alone, one NumPy process, data already in memory: the speed reference for the mixture.
Run on an idle machine -> results/tables/scda_one_process.csv"""
import time

import numpy as np
import pandas as pd

import data
import scda

X, y = data.hyperplane(2_000_000)
lo, hi = X.min(0), X.max(0)
X = 2 * (X - lo) / (hi - lo) - 1
rows = []
for trial in range(3):
    rff = scda.RFF(X.shape[1], gamma=0.1)
    start = time.perf_counter()
    out = scda.simulate(X, y, rff, 100.0, 3, 1, 500_000)
    seconds = time.perf_counter() - start
    rows.append({"trial": trial + 1, "records_per_s": round(len(y) / seconds), "accuracy": round(out["acc"], 4)})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/tables/scda_one_process.csv", index=False)
