"""Every chart of the report, drawn from the files in results/tables/ (plus two runs over the streams).

  ./run.sh make_figures.py     -> results/figures/*.png and results/values/*.csv
"""
import ast
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

import data
import fast
import fast_experiments as fe
import scda

R = Path(__file__).parent / "results" / "tables"
FIG, VAL = R.parent / "figures", R.parent / "values"
FIG.mkdir(exist_ok=True)
VAL.mkdir(exist_ok=True)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7"]
INK, GRID = "#1a1a19", "#dddcd8"
NICE = {"electricity": "Electricity", "airlines": "Airlines", "sea": "SEA", "hyperplane": "Hyperplane"}
NAMES = list(NICE)
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "lines.linewidth": 2})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def keep(frame, name):
    frame.to_csv(VAL / f"{name}.csv", index=False)


def legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=min(len(labels), 4), loc="lower center", bbox_to_anchor=(0.5, 1.0))


def bars(name, labels, series, ylabel, ylim=None, fmt="{:.1f}", errors=None, size=(7.6, 3.5)):
    """series: {legend name: values}."""
    fig, ax = plt.subplots(figsize=size)
    x, w = np.arange(len(labels)), 0.82 / len(series)
    for i, (label, vals) in enumerate(series.items()):
        b = ax.bar(x - 0.41 + w * (i + 0.5), vals, w - 0.02, color=COLORS[i], label=label,
                   yerr=None if errors is None else errors, capsize=4, ecolor="#55544e")
        ax.bar_label(b, labels=[fmt.format(v) for v in vals], fontsize=8 if len(series) > 2 else 8.5, padding=2)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if ylim:
        ax.set_ylim(*ylim)
    if len(series) > 1:
        legend(fig, ax)
    fig.tight_layout()
    save(fig, name)
    keep(pd.DataFrame({"label": [l.replace("\n", " ") for l in labels], **series}), name)


def lines(name, frames, x, series, xlabel, ylabel, logx=True, ticks=None, zero=False):
    """One small panel per entry of frames = {title: dataframe}; series = {legend: column}."""
    fig, axes = plt.subplots(1, len(frames), figsize=(2.55 * len(frames), 2.7), squeeze=False)
    for ax, (title, frame) in zip(axes[0], frames.items()):
        for i, (label, column) in enumerate(series.items()):
            ax.plot(frame[x], frame[column], marker="o", ms=4, color=COLORS[i], label=label)
        if logx:
            ax.set_xscale("log", base=2)
        if ticks:
            ax.set_xticks(ticks, ticks)
        if zero:  # speeds and accuracies compared as sizes: do not magnify noise
            ax.set_ylim(0, 1.15 * frame[list(series.values())].max().max())
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel)
    axes[0][0].set_ylabel(ylabel)
    if len(series) > 1:
        legend(fig, axes[0][0])
    fig.tight_layout()
    save(fig, name)
    keep(pd.concat([f[[x, *series.values()]].assign(panel=t) for t, f in frames.items()]), name)


# ---------------------------------------------------------------- block diagrams
def diagram(name, height, boxes, arrows, extra=None):
    fig, ax = plt.subplots(figsize=(8, 8 * height / 100))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, height)
    ax.axis("off")
    for x, y, w, h, text, blue in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2",
                                    fc="#e3eefb" if blue else "#f1f0ec", ec=COLORS[0] if blue else "#8a897f", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.2)
    for a, b in arrows:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#55544e", lw=1.2))
    if extra:
        extra(ax)
    save(fig, name)


def pipeline_diagrams():
    parts = [(x, 44, 22, 12, f"Partition {k}\ntime slice {k}\npredict, then learn", True)
             for x, k in ((6, "1"), (39, "2"), (72, "K"))]
    boxes = [(13, 104, 74, 8, "Data streams\nElectricity, Airlines (OpenML); SEA, Hyperplane (generated)", False),
             (20, 90, 60, 8, "Preprocessing\nscale to [-1, 1], labels to -1 / +1, micro-batch files", False),
             (20, 77, 60, 7, "HDFS: parquet files for each micro-batch", False),
             (20, 63, 60, 8, "Spark Structured Streaming (foreachBatch)\nbroadcast the current model", False),
             *parts,
             (20, 26, 60, 9, "Merge on the driver\naverage the weights (or an enclosing-ball rule)", False),
             (20, 13, 60, 7, "Checkpoint the merged model to HDFS", False),
             (20, 1, 60, 7, "Metrics: prequential accuracy, throughput, latency", False)]
    arrows = [((50, a - 0.6), (50, b)) for a, b in [(104, 98.6), (90, 84.6), (77, 71.6), (26, 20.6), (13, 8.6)]]
    for x in (6, 39, 72):
        arrows += [((50, 62.4), (x + 11, 56.8)), ((x + 11, 43.4), (50, 35.8))]

    def loop(ax):
        ax.plot([80.6, 96, 96], [30.5, 30.5, 67], color="#55544e", lw=1.2)
        ax.annotate("", xy=(80.8, 67), xytext=(96, 67), arrowprops=dict(arrowstyle="-|>", color="#55544e"))
        ax.text(98, 49, "next micro-batch", rotation=90, ha="center", va="center", fontsize=9)
        ax.text(66.5, 50, "...", fontsize=14, ha="center")

    diagram("block_pipeline", 115, boxes, arrows, loop)

    experts = [(1, "SCDA-III\n3 kernel widths", True), (26, "Logistic learner\nsame 3 feature sets", True),
               (51, "Linear logistic\nlearner", True), (76, "Previous\nlabel", True)]
    boxes = [(25, 50, 50, 7, "New record (numeric columns, plus delay rates for Airlines)", False),
             *[(x, 31, 21, 11, text, blue) for x, text, blue in experts],
             (20, 15, 60, 8, "Hedge: weighted vote of 8 experts = prediction", False),
             (20, 1, 60, 8, "True label arrives: every expert learns,\nwrong experts lose weight", False)]
    arrows = [((50, 49.4), (x + 10.5, 42.8)) for x, _, _ in experts]
    arrows += [((x + 10.5, 30.4), (50, 23.8)) for x, _, _ in experts] + [((50, 14.4), (50, 9.8))]
    diagram("block_mixture", 58, boxes, arrows)


# ---------------------------------------------------------------- streams
def streams():
    """Share of positive labels in 100 windows per stream, and accuracy in the same windows."""
    params = json.loads((R / "params.json").read_text())
    settings = json.loads((R / "fast_params.json").read_text())
    share, over_time = {}, {}
    for name in NAMES:
        X, cat, cards, y = fe.stream(name)
        p = params[name]
        base = scda.simulate(X, y, scda.RFF(X.shape[1], gamma=p["gamma"]), p["C"], 3, 1)["pred"]
        mix = fast.simulate(fast.Model(X.shape[1], cards, **settings[name]), X, cat, y, 8, 1000)[0]
        windows = np.array_split(np.arange(len(y)), 100)
        records = [int(w[-1]) + 1 for w in windows]
        share[NICE[name]] = pd.DataFrame(
            {"records": records, "positive": [100 * np.mean(y[w] == 1) for w in windows]})
        over_time[NICE[name]] = pd.DataFrame(
            {"records": records, "scda": [100 * np.mean(base[w] == y[w]) for w in windows],
             "mixture": [100 * np.mean(mix[w] == y[w]) for w in windows]})
        print("streamed", name, flush=True)
    for stem, frames, series, ylabel in (
            ("stream_labels", share, {"positive class": "positive"}, "positive (%)"),
            ("accuracy_over_time", over_time,
             {"SCDA-III, one learner": "scda", "expert mixture, 8 partitions": "mixture"}, "accuracy (%)")):
        fig, axes = plt.subplots(4, 1, figsize=(7.6, 7.4))
        for ax, (title, frame) in zip(axes, frames.items()):
            for i, column in enumerate(series.values()):
                ax.plot(frame.records, frame[column], color=COLORS[i], lw=1.3, label=list(series)[i])
            if title == "SEA":  # the generator changes the threshold here
                for at in (25_000, 50_000, 75_000):
                    ax.axvline(at, color="#55544e", ls="--", lw=1)
            ax.set_title(title, fontsize=10)
            ax.set_ylabel(ylabel)
        axes[-1].set_xlabel("records seen")
        if len(series) > 1:
            legend(fig, axes[0])
        fig.tight_layout()
        save(fig, stem)
        keep(pd.concat([f.assign(stream=t) for t, f in frames.items()]), stem)


# ---------------------------------------------------------------- results
def single_learner():
    b = pd.read_csv(R / "baselines.csv").set_index("data").loc[NAMES]
    bars("baselines", list(NICE.values()),
         {k.replace("previous_label", "previous label"): (100 * b[k]).tolist()
          for k in ("previous_label", "StreamSVM", "SCDA-I", "SCDA-II", "SCDA-III")},
         "accuracy (%)", (0, 110), "{:.0f}", size=(9.2, 3.6))


def merging():
    p = pd.read_csv(R / "partitions.csv")

    def pick(name, how, rule, K=8):
        row = p[(p.data == name) & (p["assign"] == how) & (p.rule == rule) & (p.K == K)]
        return float(100 * row.accuracy.iloc[0])

    bars("merge_rules", list(NICE.values()),
         {"one learner": [pick(n, "rr", "mean", 1) for n in NAMES],
          "time slices, mean": [pick(n, "block", "mean") for n in NAMES],
          "interleaved, mean": [pick(n, "rr", "mean") for n in NAMES],
          "time slices, enclose": [pick(n, "block", "enclose") for n in NAMES]},
         "accuracy (%)", (0, 112), size=(9.2, 3.6))
    rules = {r: r for r in ("mean", "recency", "recentre", "enclose")}
    for how, stem in (("block", "partitions_block"), ("rr", "partitions_interleaved")):
        frames = {}
        for n in NAMES:
            t = p[(p.data == n) & (p["assign"] == how) & (p.rule != "no merge")]
            frames[NICE[n]] = (100 * t.pivot(index="K", columns="rule", values="accuracy")).reset_index()
        lines(stem, frames, "K", rules, "partitions", "accuracy (%)", ticks=[1, 2, 4, 8, 16])
    radius = {}
    for n in NAMES:
        t = p[(p.data == n) & (p["assign"] == "block") & (p.rule != "no merge")]
        radius[NICE[n]] = t.pivot(index="K", columns="rule", values="final_radius").reset_index()
    lines("radius", radius, "K", rules, "partitions", "final ball radius", ticks=[1, 2, 4, 8, 16])
    s = pd.read_csv(R / "batch_skew.csv")
    frames = {}
    for n in NAMES:
        t = s[(s.data == n) & (s.rule == "mean")]
        frames[NICE[n]] = (100 * t.pivot(index="batch", columns="assign", values="accuracy")).reset_index()
    lines("batch_size", frames, "batch", {"time slices": "block", "interleaved": "rr", "feature skew": "skew"},
          "micro-batch size", "accuracy (%)", ticks=[250, 1000, 4000])


def spark_speed():
    s = pd.read_csv(R / "spark.csv")
    groups = {"Airlines, batch 10,000": ("airlines", 10_000), "Airlines, batch 50,000": ("airlines", 50_000),
              "SEA, batch 10,000": ("sea", 10_000)}
    frames = {}
    for title, (n, batch) in groups.items():
        t = s[(s.data == n) & (s.batch == batch)].sort_values("K").copy()
        t["thousand"] = t.events_per_s / 1000
        t["p50"], t["p95"] = t.latency_ms_p50 / 1000, t.latency_ms_p95 / 1000
        frames[title] = t
    lines("spark_throughput", frames, "K", {"throughput": "thousand"}, "partitions", "thousand records/s",
          ticks=[1, 2, 4, 8, 16], zero=True)
    lines("spark_latency", frames, "K", {"median": "p50", "95th percentile": "p95"}, "partitions",
          "seconds per micro-batch", ticks=[1, 2, 4, 8, 16])
    lines("spark_merge_time", frames, "K", {"merge": "merge_ms"}, "partitions", "milliseconds",
          ticks=[1, 2, 4, 8, 16])


def drift():
    d = pd.read_csv(R / "drift_detection.csv")
    d = d[d.drifts > 0]
    order = [("threshold", 0.0), ("threshold", 0.1), ("rotation", 0.0), ("rotation", 0.1)]
    value = lambda signal: [int(d[(d.stream == s) & (d.noise == z) & (d.signal == signal)].detected.iloc[0])
                            for s, z in order]
    bars("drift_detection", ["threshold\nno noise", "threshold\n10% noise", "rotation\nno noise", "rotation\n10% noise"],
         {"batch error rate": value("error"), "disagreement between partitions": value("spread")},
         "drifts detected (of 45)", (0, 50), "{:.0f}")
    a = pd.read_csv(R / "adaptive.csv")
    a = a[a.batch == 1000]
    names = ["electricity", "airlines", "sea", "hyperplane", "threshold-drift", "rotation-drift"]
    bars("adaptive_merging", [NICE.get(n, n.replace("-", "\n")) for n in names],
         {p: [100 * float(a[(a.data == n) & (a.policy == p)].accuracy.iloc[0]) for n in names]
          for p in ("fixed 1", "fixed 8", "adaptive (error)", "adaptive (spread)")},
         "accuracy (%)", (0, 112), size=(9.6, 3.6))


def learner_split():
    records = (18, 50, 64, 7, "Micro-batch: every task gets all the records, in order", False)
    tasks = [(x, 31, 22, 11, f"Spark task {k}\nlearners of\nkernel width {k}", True) for x, k in ((6, "1"), (39, "2"), (72, "K"))]
    boxes = [records, *tasks, (20, 15, 60, 8, "Driver: Hedge combines all the votes, record by record", False),
             (20, 1, 60, 8, "Prediction; learner states kept for the next micro-batch", False)]
    arrows = [((50, 49.4), (x + 11, 42.8)) for x in (6, 39, 72)] + [((x + 11, 30.4), (50, 23.8)) for x in (6, 39, 72)]
    diagram("block_split", 58, boxes, arrows + [((50, 14.4), (50, 9.8))])

    a = pd.read_csv(R / "split_accuracy.csv").set_index("data").loc[NAMES]
    old = pd.read_csv(R / "fast_accuracy.csv").set_index("data").loc[NAMES]
    bars("split_accuracy", list(NICE.values()),
         {"SCDA-III": (100 * a.paper_scda3).tolist(), "data split, 8 partitions": (100 * old.mixture_K8).tolist(),
          "learners split, 3 widths": (100 * a.panel_3_widths).tolist(),
          "learners split, 12 widths": (100 * a.panel_12_widths).tolist()},
         "accuracy (%)", (0, 112), size=(9.6, 3.6))
    f = pd.read_csv(R / "split_fresh.csv").groupby("data").mean().loc[["sea", "hyperplane"]]
    columns = {"SCDA-III": "paper_scda3", "data split, 8 partitions": "data_split_8",
               "learners split, 3 widths": "learner_split_3", "learners split, 12 widths": "learner_split_12"}
    bars("split_fresh", ["SEA\n(5 new seeds)", "Hyperplane\n(5 new seeds)"],
         {k: (100 * f[v]).tolist() for k, v in columns.items()}, "mean accuracy (%)", (0, 112), size=(8.4, 3.6))

    s = pd.read_csv(R / "split_speed.csv")
    alone = pd.read_csv(R / "split_scda_one_process.csv").records_per_s
    groups = [alone] + [s[(s.panel == p) & (s.engine == e)].records_per_s
                        for p in ("3 widths", "12 widths") for e in ("one process", "spark")]
    mid = [g.median() / 1000 for g in groups]
    spread = np.array([[g.median() - g.min() for g in groups], [g.max() - g.median() for g in groups]]) / 1000
    bars("split_speed", ["SCDA alone\none process", "3 widths\none process", "3 widths\nSpark",
                         "12 widths\none process", "12 widths\nSpark"],
         {"median, with min-max": mid}, "thousand records/s", (0, 1.25 * max(g.max() for g in groups) / 1000),
         "{:.0f}", errors=spread)


def mixture():
    a = pd.read_csv(R / "fast_accuracy.csv").set_index("data").loc[NAMES]
    bars("mixture_accuracy", list(NICE.values()),
         {"previous label": (100 * a.previous_label).tolist(), "SCDA-III": (100 * a.paper_scda3).tolist(),
          "mixture, 1 partition": (100 * a.mixture_K1).tolist(), "mixture, 8 partitions": (100 * a.mixture_K8).tolist()},
         "accuracy (%)", (0, 112), size=(9.2, 3.6))
    frames = {NICE[n]: pd.DataFrame({"K": [1, 4, 8, 16], "acc": [100 * a.loc[n, f"mixture_K{k}"] for k in (1, 4, 8, 16)]})
              for n in NAMES}
    lines("mixture_partitions", frames, "K", {"mixture": "acc"}, "partitions", "accuracy (%)", ticks=[1, 4, 8, 16], zero=True)

    text = (R / "audit.txt").read_text()
    section = lambda i: re.split(r"(?m)^(?=\d\. )", text)[i]
    grid = [re.search(rf"{n} worst ([\d.]+) median ([\d.]+) best ([\d.]+)", section(3)).groups() for n in NAMES]
    bars("mixture_settings", list(NICE.values()),
         {label: [100 * float(g[i]) for g in grid] for i, label in enumerate(("worst setting", "median", "best"))}
         | {"SCDA-III": (100 * a.paper_scda3).tolist()}, "accuracy (%)", (0, 112), size=(9.2, 3.6))
    muted = [ast.literal_eval(re.search(rf"{n} (\[.*?\])", section(5)).group(1)) for n in NAMES]
    bars("mixture_without_scda", list(NICE.values()),
         {"with SCDA experts": (100 * a.mixture_K8).tolist(), "SCDA experts muted": [100 * m[1] for m in muted]},
         "accuracy (%), 8 partitions", (0, 108))
    fresh = [ast.literal_eval(re.search(rf"{n} mean \[.*?\] (\[.*?\])", section(4)).group(1)) for n in ("sea", "hyperplane")]
    bars("fresh_seeds", ["SEA\n(5 new seeds)", "Hyperplane\n(5 new seeds)"],
         {label: [100 * f[i] for f in fresh] for i, label in enumerate(("SCDA-III", "mixture, 1 partition", "mixture, 8 partitions"))},
         "mean accuracy (%)", (0, 112))

    s = pd.read_csv(R / "fast_speed.csv")
    g = s.groupby(["engine", "partitions"]).records_per_s.agg(["median", "min", "max"]) / 1000
    keys = [("one process", 1)] + [("spark", k) for k in (1, 2, 4, 8, 16)]
    mid = [g.loc[k, "median"] for k in keys]
    spread = np.array([[g.loc[k, "median"] - g.loc[k, "min"] for k in keys],
                       [g.loc[k, "max"] - g.loc[k, "median"] for k in keys]])
    bars("mixture_speed", ["one\nprocess", "Spark 1", "Spark 2", "Spark 4", "Spark 8", "Spark 16"],
         {"mixture (median, with min-max)": mid}, "thousand records/s", (0, 330), "{:.0f}", errors=spread)


if __name__ == "__main__":
    pipeline_diagrams()
    single_learner()
    merging()
    spark_speed()
    drift()
    mixture()
    learner_split()
    streams()
    print(len(list(FIG.glob("*.png"))), "figures,", len(list(VAL.glob("*.csv"))), "value files")
