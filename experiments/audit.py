"""Checks of the assumptions behind the reported numbers. Run: ./run.sh audit.py  (writes results/tables/audit.txt)"""
import itertools
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

import data
import fast
import fast_experiments as fe
import scda

HERE = Path(__file__).resolve().parents[1]
SRC = Path(fast.__file__).parent
par = json.loads((HERE / "results" / "tables" / "params.json").read_text())
chosen = json.loads((HERE / "results" / "tables" / "fast_params.json").read_text())
lines = []


def say(*parts):
    lines.append(" ".join(map(str, parts)))
    print(lines[-1], flush=True)


def score(pred, y):
    """Accuracy on the last 90%: the first 10% was used for tuning."""
    n = len(y) // 10
    return round(float(np.mean(pred[n:] == y[n:])), 4)


say("1. Does merging help? SCDA-III, 8 time slices, micro-batch 1000, accuracy on the whole stream")
for name in data.NAMES:
    X, y = data.load(name)
    p = par[name]
    rff = scda.RFF(X.shape[1], gamma=p["gamma"])
    Phi = rff(X)
    result = {}
    for mode in ("mean", "last slice only", "no merge"):
        ball, own, correct = scda.empty_ball(rff.dim), [scda.empty_ball(rff.dim)] * 8, 0
        for lo in range(0, len(y), 1000):
            n = len(y[lo : lo + 1000])
            edges = [lo + -(-k * n // 8) for k in range(9)]
            new, counts = [], []
            for k, (a, b) in enumerate(zip(edges, edges[1:])):
                if b > a:
                    own[k], pred = scda.process(own[k] if mode == "no merge" else ball, Phi[a:b], y[a:b], p["C"], 3)
                    new.append(own[k])
                    counts.append(b - a)
                    correct += int(np.sum(pred == y[a:b]))
            if mode == "mean":
                ball = scda.merge(new, ball["s"], counts, p["C"], "mean")[0]
            elif mode == "last slice only":
                ball = new[-1]
        result[mode] = round(correct / len(y), 4)
    say(" ", name, result)

say("2. Scaling features with the first 10% only (no look-ahead)")
for name in ("electricity", "airlines"):
    raw, y = data.read_arff(name)
    n = len(y) // 10
    lo, hi = raw[:n].min(0), raw[:n].max(0)
    X = 2 * (raw - lo) / np.where(hi > lo, hi - lo, 1) - 1
    cat, cards = data.categorical(name)
    cat = cat if cards else np.zeros((len(y), 0), np.int32)
    model = fast.Model(X.shape[1], cards, **chosen[name])
    scda_pred = scda.simulate(X, y, scda.RFF(X.shape[1], gamma=par[name]["gamma"]), par[name]["C"], 3, 1)["pred"]
    say(" ", name, {f"mixture K={K}": score(fast.simulate(model, X, cat, y, K, 1000)[0], y) for K in (1, 8)},
        "SCDA-III", score(scda_pred, y))

say("3. All 27 learning-rate settings, 8 partitions (not only the chosen one)")
for name in data.NAMES:
    X, cat, cards, y = fe.stream(name)
    acc = [score(fast.simulate(fast.Model(X.shape[1], cards, C=par[name]["C"], lr_rff=a, lr_lin=b, eta=c),
                               X, cat, y, 8, 1000)[0], y)
           for a, b, c in itertools.product((0.5, 2.0, 8.0), (0.01, 0.05, 0.2), (0.05, 0.3, 1.0))]
    say(" ", name, "worst", min(acc), "median", round(float(np.median(acc)), 4), "best", max(acc))

say("4. Synthetic streams with seeds never used for design or tuning (1-5)")
for name in ("sea", "hyperplane"):
    rows = []
    for seed in range(1, 6):
        X, y = data.sea(seed=seed) if name == "sea" else data.hyperplane(seed=seed)
        X = X / 5 - 1 if name == "sea" else 2 * X - 1  # scaled by the known generator ranges
        cat = np.zeros((len(y), 0), np.int32)
        model = fast.Model(X.shape[1], **chosen[name])
        base = scda.simulate(X, y, scda.RFF(X.shape[1], gamma=par[name]["gamma"]), par[name]["C"], 3, 1)["pred"]
        rows.append([score(p, y) for p in (base, *(fast.simulate(model, X, cat, y, K, 1000)[0] for K in (1, 8)))])
    r = np.array(rows)
    say(" ", name, "mean [SCDA-III, mixture K=1, mixture K=8]", r.mean(0).round(4).tolist(),
        "| mixture K=8 beats SCDA-III on", int((r[:, 2] > r[:, 0]).sum()), "of 5 seeds")

say("5. Mixture with its three SCDA experts muted, accuracy at K=1 and K=8")
muted = Path(tempfile.mkdtemp())
source = (SRC / "kernel.c").read_text()
line = "vote[e] = a >= 0 ? 1 : -1;"
assert line in source
(muted / "kernel.c").write_text(source.replace(line, "vote[e] = 0;"))
fast.HERE, fast._lib = muted, None  # build and load the muted kernel
for name in data.NAMES:
    X, cat, cards, y = fe.stream(name)
    model = fast.Model(X.shape[1], cards, **chosen[name])
    say(" ", name, [score(fast.simulate(model, X, cat, y, K, 1000)[0], y) for K in (1, 8)])
fast.HERE, fast._lib = SRC, None
shutil.rmtree(muted)

say("6. Is Airlines in time order?")
raw, y = data.read_arff("airlines")
day, clock = raw[:, 1], raw[:, 2]
say("  day changes", int((np.diff(day) != 0).sum()), "| clock goes back within a day",
    int(((np.diff(clock) < 0) & (np.diff(day) == 0)).sum()), "times in", len(y), "rows")

(HERE / "results" / "tables" / "audit.txt").write_text("\n".join(lines) + "\n")
