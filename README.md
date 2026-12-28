# BD-39: Distributed SCDA on Spark Structured Streaming

Scalable Concept Drift Adaptation (SCDA; Hu, Li, Lu & Hu, 2024,
[doi](https://doi.org/10.1007/s40747-024-01524-x)) reproduced, run in parallel on Spark Structured
Streaming with HDFS, and compared with an extension: a weighted mixture of small online learners.
Classical online machine learning only; no deep learning or pretrained model.

The full write-up is in [docs/BD39_Project_Report.docx](docs/BD39_Project_Report.docx).

## Run

Needs Linux or WSL with Hadoop (HDFS configured), Java 17 and GCC. From the project folder:

```bash
./setup.sh                        # once: Python 3.11 and PySpark 3.5 in ~/bd39-venv
./run.sh data.py                  # download or generate the four streams
./run.sh test_scda.py             # also test_fast.py, test_recovery.py
./run.sh experiments.py accuracy  # also: spark, plots
./run.sh drift_experiments.py     # also: spark
./run.sh fast_experiments.py      # also: spark
./run.sh split_learners.py        # learners split across Spark tasks
./run.sh audit.py                 # checks of the assumptions behind the numbers
./run.sh speed_scda.py            # one-process SCDA speed
./run.sh make_figures.py          # all report charts
python report/build_report.py <commit>   # Word report (needs python-docx)
```

## Layout

`run.sh` finds a script by its name in the code folders.

| Path | Contents |
|---|---|
| `src/` | SCDA (`scda.py`), data streams, distributed SCDA with HDFS checkpoints (`spark_job.py`), the expert mixture (`kernel.c`, `fast.py`, `fast_job.py`), learner split (`split_learners.py`) |
| `experiments/` | the scripts that produce `results/tables/`, including the assumption checks (`audit.py`) |
| `tests/` | the three test programs |
| `report/` | chart and Word report builders |
| `results/` | `tables/`, `figures/`, chart `values/`, run output `logs/` |
| `docs/`, `assets/` | the report and the logo on its cover |
| `data/` | downloaded datasets, not committed |

## Main results

- Time slices with weight averaging keep SCDA near one-learner accuracy up to 8 partitions; a merge
  rule that guarantees enclosure lowers accuracy badly.
- Partitioning does not make SCDA meaningfully faster at these data sizes.
- The mixture is clearly more accurate on Airlines and slightly on Electricity, but not on the
  synthetic streams at 8 partitions. On a long stream it runs faster on Spark than the same model in
  one process, but not consistently faster than SCDA alone.
- Splitting the learners instead of the data gives practically one-process predictions; a 12-width panel
  ran 1.5 to 4.0 times faster on Spark than in one process over two sessions. A prototype, not a new algorithm.
- Everything was measured on one machine. The mixture assumes each label arrives before the next
  record.
