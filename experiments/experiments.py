"""All tables and figures of the report.

  python experiments.py accuracy   # NumPy micro-batch simulation (no cluster needed)
  python experiments.py spark      # Spark + HDFS: throughput, latency, agreement check
  python experiments.py plots
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import data
import scda

OUT = Path(__file__).resolve().parents[1] / "results" / "tables"
RULES = ["enclose", "recentre", "mean", "recency"]
PARTS = [1, 2, 4, 8, 16]
BATCH = 1000


def tune():
    """The paper does not report C or the kernel width: grid-search both on the first 10% of
    each stream with sequential SCDA-III, then keep them fixed everywhere."""
    best = {}
    for name in data.NAMES:
        X, y = data.load(name)
        n = len(y) // 10
        scores = []
        for gamma in (0.05, 0.1, 0.5, 1.0, 2.0):
            rff = scda.RFF(X.shape[1], gamma=gamma)
            for C in (1.0, 10.0, 100.0):
                scores.append((scda.simulate(X[:n], y[:n], rff, C, 3)["acc"], C, gamma))
        acc, C, gamma = max(scores)
        best[name] = {"C": C, "gamma": gamma}
        print(f"tuned {name}: C={C} gamma={gamma} (prefix accuracy {acc:.3f})")
    (OUT / "params.json").write_text(json.dumps(best, indent=2))
    return best


def independent(X, y, rff, C, K):
    """Lower bound: K learners that never merge."""
    Phi = rff(X)
    correct = sum((scda.process(scda.empty_ball(rff.dim), Phi[k::K], y[k::K], C, 3)[1] == y[k::K]).sum() for k in range(K))
    return float(correct / len(y))


def accuracy():
    OUT.mkdir(parents=True, exist_ok=True)
    params = tune()
    baselines, sweep, settings = [], [], []
    for name in data.NAMES:
        X, y = data.load(name)
        C = params[name]["C"]
        rff = scda.RFF(X.shape[1], gamma=params[name]["gamma"])
        row = {
            "data": name,
            "rows": len(y),
            "majority": max(np.mean(y == 1), np.mean(y == -1)),
            "previous_label": np.mean(y[1:] == y[:-1]),
        }
        for v, label in enumerate(["StreamSVM", "SCDA-I", "SCDA-II", "SCDA-III"]):
            row[label] = scda.simulate(X, y, rff, C, v, K=1, batch=BATCH)["acc"]
        baselines.append(row)
        print(row, flush=True)

        for K in PARTS:
            for how in ("rr", "block"):
                for rule in RULES:
                    out = scda.simulate(X, y, rff, C, 3, K, BATCH, rule, how)
                    gap = np.nanmax(out["gap"]) if rule == "enclose" and K > 1 else np.nan
                    sweep.append({"data": name, "K": K, "assign": how, "rule": rule, "accuracy": out["acc"],
                                  "final_radius": out["radius"][-1], "max_gap": gap})
                print(name, "K", K, how, {s["rule"]: round(s["accuracy"], 4) for s in sweep[-4:]}, flush=True)
            sweep.append({"data": name, "K": K, "assign": "rr", "rule": "no merge",
                          "accuracy": independent(X, y, rff, C, K)})

        for batch in (250, 1000, 4000):
            for how in ("rr", "block", "skew"):
                for rule in RULES:
                    acc = scda.simulate(X, y, rff, C, 3, 8, batch, rule, how)["acc"]
                    settings.append({"data": name, "batch": batch, "assign": how, "rule": rule, "accuracy": acc})
    pd.DataFrame(baselines).to_csv(OUT / "baselines.csv", index=False)
    pd.DataFrame(sweep).to_csv(OUT / "partitions.csv", index=False)
    pd.DataFrame(settings).to_csv(OUT / "batch_skew.csv", index=False)


def spark():
    import spark_job

    s = spark_job.session(16)
    rows = []

    def go(**kw):
        result, pred = spark_job.run(s, **kw)
        rows.append(result)
        print({k: result[k] for k in ("data", "K", "batch", "rule", "accuracy", "events_per_s",
                                      "latency_ms_p50", "merge_ms")}, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "spark.csv", index=False)
        return result, pred

    # 1. Spark must reproduce the simulation exactly
    X, y = data.load("electricity")
    params = json.loads((OUT / "params.json").read_text())["electricity"]
    for rule in ("enclose", "mean"):
        _, pred = go(name="electricity", K=4, batch=BATCH, rule=rule)
        sim = scda.simulate(X, y, scda.RFF(X.shape[1], gamma=params["gamma"]), params["C"], 3, 4, BATCH, rule)
        same = float(np.mean(pred == sim["pred"]))
        print(f"agreement with simulation ({rule}): {same:.6f}")
        assert same > 0.999

    # 2. throughput and latency
    # large batches, so that learning time is visible next to Spark's fixed cost per micro-batch
    for name, batches in (("airlines", (10_000, 50_000)), ("sea", (10_000,))):
        for batch in batches:
            for K in PARTS:
                go(name=name, K=K, batch=batch, rule="mean")


def plots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def panel(frame, x, y, group, title, ylabel, path, panels):
        fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.4), squeeze=False)
        for ax, (col, value) in zip(axes[0], panels):
            for key, g in frame[frame[col] == value].groupby(group):
                ax.plot(g[x], g[y], marker="o", label=str(key))
            ax.set_xscale("log", base=2)
            ax.set_xticks(PARTS, PARTS)
            ax.set_title(str(value))
            ax.set_xlabel("partitions")
        axes[0][0].set_ylabel(ylabel)
        axes[0][0].legend(title=group, fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(OUT.parent / "figures" / path, dpi=150)

    sweep = pd.read_csv(OUT / "partitions.csv")
    for how in ("rr", "block"):
        panel(sweep[sweep["assign"] == how], "K", "accuracy", "rule",
              f"Prequential accuracy vs partitions ({how} partitioning)", "accuracy",
              f"accuracy_{how}.png", [("data", n) for n in data.NAMES])
    if (OUT / "spark.csv").exists():
        sp = pd.read_csv(OUT / "spark.csv")
        sp = sp[sp.data != "electricity"].sort_values("K")
        for metric, label in (("events_per_s", "events/s"), ("latency_ms_p50", "median batch latency (ms)")):
            panel(sp, "K", metric, "batch", label, label, f"{metric}.png",
                  [("data", "airlines"), ("data", "sea")])


if __name__ == "__main__":
    {"accuracy": accuracy, "spark": spark, "plots": plots}[sys.argv[1]]()
