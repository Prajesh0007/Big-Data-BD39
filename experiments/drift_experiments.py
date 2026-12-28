"""Drift alarm and self-adjusting merging.

  ./run.sh drift_experiments.py          # detection quality and accuracy (NumPy)
  ./run.sh drift_experiments.py spark    # agreement with Spark and throughput
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import data
import scda

OUT = Path(__file__).resolve().parents[1] / "results" / "tables"
K, SEGMENT, SEGMENTS, ROUNDS = 8, 10_000, 10, 8


def drifting(kind, seed, noise):
    """A stream whose concept changes at every SEGMENT boundary (so the truth is known),
    or never (kind "none")."""
    rng = np.random.default_rng(seed)
    n = SEGMENT * SEGMENTS
    X = rng.uniform(-1, 1, (n, 3))
    seg = np.arange(n) // SEGMENT
    if kind == "threshold":  # mild: SEA-like shift of x1 + x2 <= theta
        theta = np.empty(SEGMENTS)
        theta[0] = 0.0
        for i in range(1, SEGMENTS):
            theta[i] = rng.choice([t for t in (-0.4, 0.0, 0.4) if t != theta[i - 1]])
        y = np.where(X[:, 0] + X[:, 1] <= theta[seg], 1, -1)
    elif kind == "rotation":  # severe: a new random hyperplane
        W = rng.normal(size=(SEGMENTS, 3))
        y = np.where((W[seg] * X).sum(1) >= 0, 1, -1)
    else:
        y = np.where(X[:, 0] + X[:, 1] <= 0, 1, -1)
    y = np.where(rng.random(n) < noise, -y, y)
    return X, y.astype(np.int8)


def detection(seeds=5, batch=1000):
    """Recall within 3 micro-batches of a true drift, and false alarms, for both signals."""
    rows = []
    rff = scda.RFF(3, gamma=0.1)
    for kind in ("threshold", "rotation", "none"):
        for noise in (0.0, 0.1):
            found = {"error": [0, 0, 0], "spread": [0, 0, 0]}  # hits, drifts, false alarms
            for seed in range(seeds):
                X, y = drifting(kind, seed, noise)
                truth = [] if kind == "none" else [i * SEGMENT // batch for i in range(1, SEGMENTS)]
                ball = scda.empty_ball(rff.dim)
                states = {s: scda.controller() for s in found}
                alarms = {s: [] for s in found}
                for b in range(len(y) // batch):
                    Xb, yb = X[b * batch : (b + 1) * batch], y[b * batch : (b + 1) * batch]
                    pid = scda.assign(Xb, K, "block")
                    out = [scda.process(ball, rff(Xb[pid == k]), yb[pid == k], 100.0, 3) for k in range(K)]
                    ball, info = scda.merge([o[0] for o in out], ball["s"], np.bincount(pid), 100.0, "mean")
                    value = {"error": np.mean(np.concatenate([o[1] for o in out]) != yb), "spread": info["spread"]}
                    for s in found:
                        states[s] = scda.control(states[s], value[s], batch, ROUNDS, s)
                        if states[s]["alarm"]:
                            alarms[s].append(b)
                for s, c in found.items():
                    c[0] += sum(any(t <= a <= t + 2 for a in alarms[s]) for t in truth)
                    c[1] += len(truth)
                    c[2] += sum(not any(t <= a <= t + 2 for t in truth) for a in alarms[s])
            for s, (hits, drifts, false) in found.items():
                rows.append({"stream": kind, "noise": noise, "signal": s, "detected": hits,
                             "drifts": drifts, "false_alarms": false})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "drift_detection.csv", index=False)


def adaptation():
    """Accuracy and number of merges: fixed merge frequency against the self-adjusting one."""
    params = json.loads((OUT / "params.json").read_text())
    streams = [(n, *data.load(n), params[n]["C"], params[n]["gamma"]) for n in data.NAMES]
    streams += [(f"{kind}-drift", *drifting(kind, 0, 0.0), 100.0, 0.1) for kind in ("threshold", "rotation")]
    rows = []
    for name, X, y, C, gamma in streams:
        rff = scda.RFF(X.shape[1], gamma=gamma)
        for batch in (1000, 4000):  # the alarm needs 5 calm micro-batches of history
            policies = [("fixed 1", batch, {}), (f"fixed {ROUNDS}", batch // ROUNDS, {}),
                        ("adaptive (error)", batch, {"rounds": ROUNDS, "signal": "error"}),
                        ("adaptive (spread)", batch, {"rounds": ROUNDS, "signal": "spread"})]
            for label, size, kw in policies:
                out = scda.simulate(X, y, rff, C, 3, K, size, "mean", "block", **kw)
                rows.append({"data": name, "batch": batch, "policy": label, "accuracy": out["acc"],
                             "merges": out["merges"], "alarms": len(out["alarms"])})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "adaptive.csv", index=False)


def spark():
    import spark_job

    s = spark_job.session(16)
    X, y = data.load("sea")
    params = json.loads((OUT / "params.json").read_text())["sea"]
    _, pred = spark_job.run(s, "sea", K=K, batch=1000, rounds=ROUNDS)
    sim = scda.simulate(X, y, scda.RFF(X.shape[1], gamma=params["gamma"]), params["C"], 3, K, 1000,
                        rounds=ROUNDS)
    assert sim["alarms"], "no alarm, so the agreement check would prove nothing"
    same = float(np.mean(pred == sim["pred"]))
    print(f"agreement with simulation (adaptive, alarms at {sim['alarms']}): {same:.6f}")
    assert same > 0.999

    rows = []
    batch = 2000
    for name in ("sea", "electricity"):
        for label, size, rounds in (("fixed 1", batch, 1), (f"fixed {ROUNDS}", batch // ROUNDS, 1),
                                    ("adaptive (error)", batch, ROUNDS)):
            result, _ = spark_job.run(s, name, K=4, batch=size, rounds=rounds)
            rows.append({"data": name, "batch": batch, "policy": label, "accuracy": result["accuracy"],
                         "events_per_s": result["events_per_s"], "merges": result["merges"],
                         "alarms": result["alarms"]})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(OUT / "adaptive_spark.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["spark"]:
        spark()
    else:
        detection()
        adaptation()
