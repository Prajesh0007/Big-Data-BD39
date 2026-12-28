"""End-to-end speed of the expert mixture: one process against Spark Structured Streaming.

Both read the same parquet files and run the same C kernel. Each micro-batch is K files, one per
partition, so Spark needs no shuffle: a task reads its file, learns, and returns its state."""
import os
import pickle
import shutil
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import SparkSession

import data
import fast
from spark_job import HERE, ROOT, fs_of, hdfs, save_state

OUT = HERE.parent / "results" / "tables"
CACHE = Path.home() / ".cache" / "bd39" / "streams"


def session(cores):
    s = (
        SparkSession.builder.master(f"local[{cores}]")
        .appName("bd39-fast")
        # one file = one input partition: never pack two files together or split one
        .config("spark.sql.files.openCostInBytes", str(1 << 30))
        .config("spark.sql.files.maxPartitionBytes", str(1 << 30))
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "100000")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    s.sparkContext.setLogLevel("ERROR")
    for f in ("scda.py", "fast.py"):
        s.sparkContext.addPyFile(str(HERE / f))
    return s


def write_files(X, y, batch, K, folder):
    """batch-<i>-<k>.parquet, k = contiguous time slice of micro-batch i."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    files = []
    for i, lo in enumerate(range(0, len(y), batch)):
        n = len(y[lo : lo + batch])
        for k in range(K):
            a, b = lo + -(-k * n // K), lo + -(-(k + 1) * n // K)
            cols = {"pid": pa.array(np.full(b - a, k, np.int32)), "y": pa.array(y[a:b], pa.int8())}
            cols |= {f"x{j}": pa.array(X[a:b, j]) for j in range(X.shape[1])}
            files.append(folder / f"batch-{i:05d}-{k:02d}.parquet")
            pq.write_table(pa.table(cols), files[-1])
    return files


def arrays(frame, f):
    X = np.column_stack([frame[f"x{j}"].to_numpy() for j in range(f)])
    return X, np.zeros((len(frame), 0), np.int32), frame["y"].to_numpy()


def single_process(model, files):
    """The baseline: one Python process reads each micro-batch from disk and learns it."""
    state, correct, rows = model.new_state(), 0, 0
    started = time.perf_counter()
    for path in files:
        X, cat, y = arrays(pq.read_table(path).to_pandas(), model.f)
        state, pred = model.learn(state, X, cat, y)
        correct += int(np.sum(pred == y))
        rows += len(y)
    return rows, correct / rows, time.perf_counter() - started


def distributed(spark, model, files, K, tag):
    source, ckpt = f"{ROOT}/fast/{tag}", f"{ROOT}/checkpoints/fast-{tag}"
    hdfs("-rm", "-r", "-f", "-skipTrash", source, ckpt)
    hdfs("-mkdir", "-p", source, ckpt + "/state")
    hdfs("-put", *map(str, files), source)
    # the file source takes files in order of modification time: make that the arrival order
    base = int(time.time() * 1000) - len(files) * 1000
    for i, f in enumerate(files):
        fs, p = fs_of(spark, f"{source}/{f.name}")
        fs.setTimes(p, base + (i // K) * 1000, -1)

    memo = {"state": model.new_state()}
    total = {"rows": 0, "correct": 0}

    def on_batch(df, batch_id):
        start = memo["state"]
        shared = spark.sparkContext.broadcast(start)

        def local(frames):
            frames = list(frames)
            if not frames:
                return
            for pid, part in pd.concat(frames).groupby("pid"):
                X, cat, y = arrays(part, model.f)
                new, pred = model.learn(shared.value, X, cat, y)
                yield pd.DataFrame([(pid, len(y), int(np.sum(pred == y)), pickle.dumps(new))],
                                   columns=["pid", "n", "correct", "state"])

        rows = df.mapInPandas(local, "pid int, n long, correct long, state binary").collect()
        shared.unpersist()
        rows.sort(key=lambda r: r.pid)
        if not rows:
            return
        memo["state"] = model.merge(start, [pickle.loads(r.state) for r in rows], [r.n for r in rows])
        total["rows"] += sum(r.n for r in rows)
        total["correct"] += sum(r.correct for r in rows)
        save_state(spark, f"{ckpt}/state/{batch_id}", memo)

    schema = spark.read.parquet(f"{source}/{files[0].name}").schema
    stream = spark.readStream.schema(schema).option("maxFilesPerTrigger", K).parquet(source)
    started = time.perf_counter()
    query = (stream.writeStream.foreachBatch(on_batch).option("checkpointLocation", ckpt + "/spark")
             .trigger(availableNow=True).start())
    query.awaitTermination()
    wall = time.perf_counter() - started
    return total["rows"], total["correct"] / total["rows"], wall


def benchmark(n=2_000_000, batch=500_000, repeats=3):  # 5M records crashed the 8 GB WSL VM
    """A long Hyperplane stream (incremental drift). The clock covers reading, learning, merging
    and checkpointing; it leaves out writing the input files and starting the Spark session."""
    X, y = data.hyperplane(n)
    X = 2 * X - 1  # uniform [0, 1] by construction, so no look-ahead scaling
    model = fast.Model(X.shape[1], C=100.0, lr_rff=2.0, lr_lin=0.05, eta=0.3)
    model.learn(model.new_state(), X[:100], np.zeros((100, 0)), y[:100])  # compile the kernel
    files = {K: write_files(X, y, batch, K, CACHE / f"hyperplane-k{K}") for K in (1, 2, 4, 8, 16)}
    del X, y
    spark = session(16)
    rows = []
    for trial in range(repeats):
        runs = [("one process", 1)] + [("spark", K) for K in files]
        for engine, K in runs:
            done, acc, wall = (single_process(model, files[1]) if engine == "one process"
                               else distributed(spark, model, files[K], K, f"hyperplane-k{K}"))
            assert done == n, (done, n)
            rows.append({"engine": engine, "partitions": K, "trial": trial, "rows": done,
                         "accuracy": acc, "seconds": wall, "records_per_s": done / wall})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(OUT / "fast_speed.csv", index=False)
    spark.stop()
    table = pd.DataFrame(rows).groupby(["engine", "partitions"])[["accuracy", "records_per_s"]].median()
    print(table)
