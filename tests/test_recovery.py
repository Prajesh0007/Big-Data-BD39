"""Needs HDFS: ./run.sh test_recovery.py
Crashes the streaming query mid-way, restarts it from the checkpoint and checks that the
restarted run predicts exactly what an uninterrupted run predicts."""
import numpy as np

import spark_job

args = dict(name="electricity", K=4, batch=500, limit=8000, rounds=4)  # alarm state must survive too
spark = spark_job.session(4)
_, full = spark_job.run(spark, **args)

save = spark_job.save_state


def save_then_crash(s, path, state):
    save(s, path, state)
    if state["id"] == 3:
        raise RuntimeError("injected crash before Spark commits batch 3")


spark_job.save_state = save_then_crash
try:
    spark_job.run(spark, **args)
    raise SystemExit("the injected crash did not happen")
except Exception as e:
    assert "injected crash" in str(e), e
spark_job.save_state = save

_, resumed = spark_job.run(spark, **args, resume=True)
done = resumed != 0
assert done.sum() == 6500 and not done[:1500].any(), done.sum()  # batches 3..15 only
assert np.array_equal(resumed[done], full[done])
print("recovery check passed: batch 3 replayed, predictions identical")
spark.stop()
