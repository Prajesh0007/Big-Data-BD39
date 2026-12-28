"""Split the learners, not the data: each Spark task runs the learners of one RBF width over every
record in order, the driver combines their votes. Predictions equal the one-process panel.

  ./run.sh split_learners.py    # -> results/tables/split_accuracy.csv, split_fresh.csv, split_speed.csv

shortcut: plain Spark tasks reading local files, no streaming or checkpoint; add them (see
fast_job.py) if the speed result is worth keeping.
"""
import ctypes as ct
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import data
import fast
import scda
from fast_experiments import OUT, stream
from fast_job import CACHE, arrays, session, write_files

WIDE = tuple(np.geomspace(0.05, 4, 12))  # fixed before looking at any score


def learner(cards, params, gamma, f):
    return fast.Model(f, cards, gammas=(gamma,), **params)


def votes_of(model, state, X, cat, y):
    votes = np.empty((len(y), 4), np.int8)  # SCDA, logistic, linear, previous label
    state, _ = model.learn(state, X, cat, y, votes)
    return state, votes


def combine(parts, y, eta, hedge):
    # same expert order as kernel.c run(): all SCDA, all logistic, linear, previous label
    votes = np.ascontiguousarray(np.column_stack(
        [v[:, 0] for v in parts] + [v[:, 1] for v in parts] + [parts[0][:, 2:]]))
    y = np.ascontiguousarray(y, np.int8)
    pred = np.empty(len(y), np.int8)
    fast._library().combine(len(y), votes.shape[1], *(ct.c_void_p(a.ctypes.data) for a in (votes, y)),
                            ct.c_double(eta), ct.c_void_p(hedge.ctypes.data), ct.c_void_p(pred.ctypes.data))
    return pred


def run(batches, gammas, params, cards, sc=None):
    """batches: callables returning (X, cat, y). sc=None runs the learners one after another."""
    f = batches[0]()[0].shape[1]
    models = [learner(cards, params, g, f) for g in gammas]
    states = [m.new_state() for m in models]
    hedge = np.zeros(2 * len(gammas) + 2)
    preds = []
    for load in batches:
        def task(j, state, load=load):
            return votes_of(learner(cards, params, gammas[j], f), state, *load())

        if sc is None:
            batch = load()
            done = [votes_of(m, s, *batch) for m, s in zip(models, states)]
        else:
            jobs = list(enumerate(states))
            done = sc.parallelize(jobs, len(jobs)).map(lambda js: task(*js)).collect()
        states = [s for s, _ in done]
        preds.append(combine([v for _, v in done], load()[2] if sc is None else labels(load),
                             params["eta"], hedge))
    return np.concatenate(preds)


def labels(load):
    return load()[2]


def accuracy():
    params = json.loads((OUT / "fast_params.json").read_text())
    base = pd.read_csv(OUT / "fast_accuracy.csv").set_index("data")
    rows = []
    for name in data.NAMES:
        X, cat, cards, y = stream(name)
        n = len(y) // 10
        batches = [lambda lo=lo: (X[lo:lo + 1000], cat[lo:lo + 1000], y[lo:lo + 1000])
                   for lo in range(0, len(y), 1000)]
        row = {"data": name, "paper_scda3": base.loc[name, "paper_scda3"]}
        for label, gammas in (("panel_3_widths", fast.GAMMAS), ("panel_12_widths", WIDE)):
            pred = run(batches, gammas, params[name], cards)
            if label == "panel_3_widths":  # self-check: splitting must change nothing
                whole, _ = fast.simulate(fast.Model(X.shape[1], cards, **params[name]), X, cat, y, 1, 1000)
                # the votes match exactly; -ffast-math can round a tied weighted sum the other way
                diff = int(np.sum(pred != whole))
                print(name, "predictions differing from the one-loop panel:", diff, flush=True)
                assert diff <= len(y) // 10_000, name
            row[label] = float(np.mean(pred[n:] == y[n:]))
        rows.append(row)
        print(row, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "split_accuracy.csv", index=False)


def fresh(seeds=range(1, 6)):
    """Synthetic streams with seeds never used for design or tuning; SCDA, data split and learner split."""
    base = json.loads((OUT / "params.json").read_text())
    chosen = json.loads((OUT / "fast_params.json").read_text())
    rows = []
    for name in ("sea", "hyperplane"):
        for seed in seeds:
            X, y = data.sea(seed=seed) if name == "sea" else data.hyperplane(seed=seed)
            X = X / 5 - 1 if name == "sea" else 2 * X - 1  # scaled by the known generator ranges
            cat, n = np.zeros((len(y), 0), np.int32), len(y) // 10
            batches = [lambda lo=lo: (X[lo:lo + 1000], cat[lo:lo + 1000], y[lo:lo + 1000])
                       for lo in range(0, len(y), 1000)]
            rff = scda.RFF(X.shape[1], gamma=base[name]["gamma"])
            preds = {"paper_scda3": scda.simulate(X, y, rff, base[name]["C"], 3, 1)["pred"],
                     "data_split_8": fast.simulate(fast.Model(X.shape[1], **chosen[name]), X, cat, y, 8, 1000)[0],
                     "learner_split_3": run(batches, fast.GAMMAS, chosen[name], ()),
                     "learner_split_12": run(batches, WIDE, chosen[name], ())}
            rows.append({"data": name, "seed": seed} | {k: float(np.mean(v[n:] == y[n:])) for k, v in preds.items()})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "split_fresh.csv", index=False)


def speed(n=2_000_000, batch=500_000, repeats=3):
    X, y = data.hyperplane(n)
    X = 2 * X - 1
    files = write_files(X, y, batch, 1, CACHE / "split")
    del X, y

    def loader(path):
        def load():
            X, cat, y = arrays(pq.read_table(path).to_pandas(), 10)
            return X, cat, y
        return load

    batches = [loader(p) for p in files]
    params = {"C": 100.0, "lr_rff": 2.0, "lr_lin": 0.05, "eta": 0.3}  # as in fast_job.benchmark
    spark = session(16)
    rows = []
    for trial in range(repeats):
        for label, gammas in (("3 widths", fast.GAMMAS), ("12 widths", WIDE)):
            preds = {}
            for engine, sc in (("one process", None), ("spark", spark.sparkContext)):
                start = time.perf_counter()
                preds[engine] = run(batches, gammas, params, (), sc)
                seconds = time.perf_counter() - start
                truth = np.concatenate([load()[2] for load in batches])
                rows.append({"panel": label, "engine": engine, "trial": trial, "seconds": seconds,
                             "records_per_s": n / seconds, "accuracy": float(np.mean(preds[engine] == truth))})
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(OUT / "split_speed.csv", index=False)
            assert np.array_equal(preds["one process"], preds["spark"])
    spark.stop()
    print(pd.DataFrame(rows).groupby(["panel", "engine"])[["records_per_s", "accuracy"]].median())


if __name__ == "__main__":
    accuracy()
    fresh()
    speed()
