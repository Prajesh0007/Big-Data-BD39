"""Accuracy and speed of the expert mixture.

  ./run.sh fast_experiments.py          # accuracy (no cluster)
  ./run.sh fast_experiments.py spark    # end-to-end speed: one process against Spark
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import data
import fast
import scda

OUT = Path(__file__).resolve().parents[1] / "results" / "tables"


def stream(name):
    X, y = data.load(name)
    cat, cards = data.categorical(name)
    return X, cat if cards else np.zeros((len(y), 0), np.int32), cards, y


def tune(name, X, cat, cards, y, C):
    """Learning rates chosen on the first 10%. That prefix is then left out of every score."""
    n = len(y) // 10
    grid = []
    for lr_rff, lr_lin, eta in itertools.product((0.5, 2.0, 8.0), (0.01, 0.05, 0.2), (0.05, 0.3, 1.0)):
        model = fast.Model(X.shape[1], cards, C=C, lr_rff=lr_rff, lr_lin=lr_lin, eta=eta)
        pred, _ = fast.simulate(model, X[:n], cat[:n], y[:n], 1, 1000)
        grid.append((float(np.mean(pred == y[:n])), lr_rff, lr_lin, eta))
    _, lr_rff, lr_lin, eta = max(grid)
    return {"C": C, "lr_rff": lr_rff, "lr_lin": lr_lin, "eta": eta}


def accuracy():
    base = json.loads((OUT / "params.json").read_text())
    settings, rows = {}, []
    for name in data.NAMES:
        X, cat, cards, y = stream(name)
        n = len(y) // 10
        settings[name] = tune(name, X, cat, cards, y, base[name]["C"])
        model = fast.Model(X.shape[1], cards, **settings[name])
        score = lambda pred: float(np.mean(pred[n:] == y[n:]))
        rff = scda.RFF(X.shape[1], gamma=base[name]["gamma"])
        row = {"data": name, "previous_label": float(np.mean(y[n:] == y[n - 1 : -1])),
               "paper_scda3": score(scda.simulate(X, y, rff, base[name]["C"], 3, 1)["pred"])}
        for K in (1, 4, 8, 16):
            row[f"mixture_K{K}"] = score(fast.simulate(model, X, cat, y, K, 1000)[0])
        if cards:  # how much of the gain is the extra columns?
            plain = fast.Model(X.shape[1], **settings[name])
            row["mixture_K1_numeric_only"] = score(
                fast.simulate(plain, X, cat[:, :0], y, 1, 1000)[0])
        rows.append(row)
        print(row, flush=True)
    (OUT / "fast_params.json").write_text(json.dumps(settings, indent=2))
    pd.DataFrame(rows).to_csv(OUT / "fast_accuracy.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["spark"]:
        import fast_job

        fast_job.benchmark()
    else:
        accuracy()
