"""Distributed SCDA on Spark Structured Streaming: one micro-batch = broadcast ball -> K local
updates -> merge on the driver -> checkpoint the merged ball to HDFS."""
import argparse
import json
import os
import pickle
import resource
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per Spark task

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

import data
import scda

HERE = Path(__file__).parent
ROOT = "/bd39"  # HDFS folder
PARAMS = HERE.parent / "results" / "tables" / "params.json"  # C and gamma chosen by experiments.py
OUT = "pid int, n long, errors long, ball binary, seq binary, pred binary, rss_mb double"


def session(cores):
    s = (
        SparkSession.builder.master(f"local[{cores}]")
        .appName("bd39-scda")
        .config("spark.sql.shuffle.partitions", str(cores))
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    s.sparkContext.setLogLevel("ERROR")
    for f in ("scda.py",):
        s.sparkContext.addPyFile(str(HERE / f))
    return s


def hdfs(*args):
    subprocess.run(["hdfs", "dfs", *args], check=True)


def fs_of(spark, path):
    jvm = spark.sparkContext._jvm
    p = jvm.org.apache.hadoop.fs.Path(path)
    return p.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration()), p


def prepare(spark, name, batch, K, how, limit):
    """Replay file set on HDFS: one parquet file per micro-batch, in arrival order."""
    X, y = data.load(name, limit)
    target = f"{ROOT}/streams/{name}-{len(y)}-b{batch}-k{K}-{how}"
    fs, done = fs_of(spark, target + "/_DONE")
    if not fs.exists(done):
        tmp = Path(tempfile.mkdtemp())
        files = []
        for i, lo in enumerate(range(0, len(y), batch)):
            Xb = X[lo : lo + batch]
            table = pa.table(
                {
                    "seq": np.arange(lo, lo + len(Xb)),
                    "pid": pa.array(scda.assign(Xb, K, how), pa.int32()),
                    "y": pa.array(y[lo : lo + batch], pa.int8()),
                    "x": pa.array(list(Xb), pa.list_(pa.float64())),
                }
            )
            files.append(tmp / f"batch-{i:06d}.parquet")
            pq.write_table(table, files[-1])
        hdfs("-rm", "-r", "-f", "-skipTrash", target)
        hdfs("-mkdir", "-p", target)
        hdfs("-put", *map(str, files), target)
        # the file source orders by modification time, so make it match arrival order
        base = int(time.time() * 1000) - len(files) * 1000
        for i, f in enumerate(files):
            fs, p = fs_of(spark, f"{target}/{f.name}")
            fs.setTimes(p, base + i * 1000, -1)
        hdfs("-touchz", target + "/_DONE")
        shutil.rmtree(tmp)
    return target, X.shape[1], y


def save_state(spark, path, state):
    fs, p = fs_of(spark, path)
    out = fs.create(p, True)
    out.write(bytearray(pickle.dumps(state)))
    out.close()


def load_state(spark, path):
    local = Path(tempfile.mkdtemp()) / "state.pkl"
    hdfs("-get", path, str(local))
    return pickle.loads(local.read_bytes())  # written by save_state above


def run(spark, name, K=4, batch=1000, variant=3, rule="mean", how="block", limit=None,
        C=None, gamma=None, trigger=None, resume=False, rounds=1, signal="error"):
    if rounds > 1 and how != "block":
        raise ValueError("self-adjusting rounds need block partitioning")
    tuned = json.loads(PARAMS.read_text()).get(name, {}) if PARAMS.exists() else {}
    C = C or tuned.get("C", 10.0)
    gamma = gamma or tuned.get("gamma", 1.0)
    source, n_features, y = prepare(spark, name, batch, K, how, limit)
    rff = scda.RFF(n_features, gamma=gamma)
    ckpt = f"{ROOT}/checkpoints/{name}-b{batch}-k{K}-{how}-v{variant}-{rule}-m{rounds}-{signal}"
    if not resume:
        hdfs("-rm", "-r", "-f", "-skipTrash", ckpt)
    hdfs("-mkdir", "-p", ckpt + "/state")

    pred = np.zeros(len(y), dtype=np.int8)  # stays 0 for rows not processed in this run
    memo = {"id": -1, "ball": scda.empty_ball(rff.dim), "ctl": scda.controller()}
    stats = {"merge_ms": [], "radius": [], "gap": [], "rss_mb": 0.0, "alarms": [], "merges": 0}

    def learn(df, ball):
        """One merge round: broadcast the ball, learn in K partitions, merge."""
        shared = spark.sparkContext.broadcast(ball)

        def local(frames):
            frames = list(frames)
            if not frames:
                return
            for pid, part in pd.concat(frames).groupby("pid"):
                part = part.sort_values("seq")
                truth = part["y"].to_numpy()
                new, p = scda.process(shared.value, rff(np.stack(part["x"].to_numpy())), truth, C, variant)
                yield pd.DataFrame(
                    [(pid, len(part), int(np.sum(p != truth)), pickle.dumps(new),
                      part["seq"].to_numpy(np.int64).tobytes(), p.tobytes(),
                      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)],
                    columns=["pid", "n", "errors", "ball", "seq", "pred", "rss_mb"],
                )

        rows = sorted(df.repartitionByRange(K, "pid").mapInPandas(local, OUT).collect(), key=lambda r: r.pid)
        shared.unpersist()
        if not rows:
            return ball, None, 0
        for r in rows:
            pred[np.frombuffer(r.seq, np.int64)] = np.frombuffer(r.pred, np.int8)
        t = time.perf_counter()
        merged, info = scda.merge(
            [pickle.loads(r.ball) for r in rows], ball["s"], [r.n for r in rows], C, rule
        )
        stats["merge_ms"].append((time.perf_counter() - t) * 1000)
        stats["merges"] += 1
        stats["gap"].append(info.get("gap", float("nan")))
        stats["rss_mb"] = max([stats["rss_mb"], *(r.rss_mb for r in rows)])
        return merged, info, sum(r.errors for r in rows)

    def on_batch(df, batch_id):
        if batch_id > 0 and memo["id"] != batch_id - 1:  # restarted: recover the last merged ball
            memo.update(load_state(spark, f"{ckpt}/state/{batch_id - 1}"))
        ball, ctl, m = memo["ball"], memo["ctl"], memo["ctl"]["m"]
        lo = batch_id * batch  # file i holds records from i * batch
        n = min(batch, len(y) - lo)
        if m > 1:  # same schedule as scda.slots
            df = df.withColumn("slot", F.expr(f"(seq - {lo}) * {m * K} div {n}")).cache()
        errors, spreads = 0, []
        for j in range(m):
            part = df if m == 1 else df.where(F.expr(f"slot div {K} = {j}")).withColumn(
                "pid", F.expr(f"cast(slot % {K} as int)")
            )
            ball, info, wrong = learn(part, ball)
            errors += wrong
            if info:
                spreads.append(info["spread"])
        if m > 1:
            df.unpersist()
        if rounds > 1:
            value = errors / n if signal == "error" else float(np.mean(spreads))
            ctl = scda.control(ctl, value, n, rounds, signal)
            if ctl["alarm"]:
                stats["alarms"].append(batch_id)
        stats["radius"].append(ball["r"])
        memo.update(id=batch_id, ball=ball, ctl=ctl)
        save_state(spark, f"{ckpt}/state/{batch_id}", memo)  # before Spark commits the batch

    schema = "seq long, pid int, y byte, x array<double>"
    stream = spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).parquet(source)
    writer = stream.writeStream.foreachBatch(on_batch).option("checkpointLocation", ckpt + "/spark")
    writer = writer.trigger(processingTime=f"{trigger} seconds") if trigger else writer.trigger(availableNow=True)
    started = time.perf_counter()
    query = writer.start()
    if trigger:  # a timed trigger never ends by itself
        query.processAllAvailable()
        query.stop()
    else:
        query.awaitTermination()
    wall = time.perf_counter() - started

    progress = [p for p in query.recentProgress if p["numInputRows"] > 0]
    steady = progress[1:] or progress  # first batch pays for worker start-up
    ms = np.array([p["durationMs"]["triggerExecution"] for p in steady])
    seen = pred != 0
    return {
        "data": name, "K": K, "rounds": rounds, "signal": signal, "batch": batch, "variant": variant, "rule": rule, "how": how,
        "C": C, "gamma": gamma, "trigger_s": trigger, "rows": int(seen.sum()),
        "accuracy": float(np.mean(pred[seen] == y[seen])) if seen.any() else None,
        # count real records: numInputRows doubles when repartitionByRange scans the source twice
        "events_per_s": float((seen.sum() - min(batch, len(y)) * (len(progress) > 1)) / (ms.sum() / 1000)),
        "latency_ms_p50": float(np.percentile(ms, 50)), "latency_ms_p95": float(np.percentile(ms, 95)),
        "merge_ms": float(np.mean(stats["merge_ms"])), "final_radius": stats["radius"][-1],
        "max_gap": float(np.nanmax(stats["gap"])) if K > 1 and rule in ("enclose", "recentre") else None,
        "merges": stats["merges"], "alarms": len(stats["alarms"]), "state_bytes": rff.dim * 8 + 24, "worker_rss_mb": stats["rss_mb"], "wall_s": wall,
    }, pred


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", choices=data.NAMES, default="electricity")
    ap.add_argument("--partitions", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--variant", type=int, choices=[0, 1, 2, 3], default=3, help="0 = StreamSVM")
    ap.add_argument("--rule", choices=["enclose", "recentre", "mean", "recency"], default="mean")
    ap.add_argument("--assign", choices=["rr", "block", "skew"], default="block")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--trigger", type=float, help="seconds; default processes as fast as possible")
    ap.add_argument("--resume", action="store_true", help="continue from the existing checkpoint")
    ap.add_argument("--rounds", type=int, default=1,
                    help="merges per micro-batch after a drift alarm; 1 = alarm off")
    ap.add_argument("--signal", choices=["error", "spread"], default="error",
                    help="what the alarm watches: error rate or disagreement between partitions")
    a = ap.parse_args()
    spark = session(max(a.partitions, 1))
    result, _ = run(spark, a.data, a.partitions, a.batch, a.variant, a.rule, a.assign, a.limit,
                    trigger=a.trigger, resume=a.resume,
                    rounds=a.rounds, signal=a.signal)
    print(json.dumps(result, indent=2))
    spark.stop()
