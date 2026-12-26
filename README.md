# BD-39: Distributed SCDA on Spark Structured Streaming

Base paper: Hu, Li, Lu & Hu, *Scalable concept drift adaptation for stream data mining*,
Complex & Intelligent Systems 10(5), 2024. https://doi.org/10.1007/s40747-024-01524-x

**Scope.** SCDA is reproduced and run on Spark as the baseline. An extension, a weighted mixture of
small online learners, is compared against it. The methods are classical online machine learning
(SVM on enclosing balls, logistic regression, Hedge weighting, random Fourier features): no deep
learning, neural network or pretrained model.

## Run it (from PowerShell, inside the project folder)

```powershell
wsl bash setup.sh
```
```powershell
wsl ./run.sh test_scda.py
```
```powershell
wsl ./run.sh test_recovery.py
```
```powershell
wsl ./run.sh spark_job.py --data airlines --partitions 4 --batch 50000
```
```powershell
wsl ./run.sh experiments.py accuracy
```
```powershell
wsl ./run.sh experiments.py spark
```
```powershell
wsl ./run.sh experiments.py plots
```

`run.sh` starts the HDFS namenode and datanode when a job needs them. Spark runs in local mode;
stream files and checkpoints are under `/bd39` on HDFS.

| File | Contents |
|---|---|
| `scda.py` | SCDA-I/II/III, StreamSVM, the four merge rules, a NumPy micro-batch simulator |
| `spark_job.py` | Structured Streaming job: broadcast, partition-local learning, merge, HDFS checkpoint |
| `data.py` | Electricity, Airlines (OpenML), SEA and Hyperplane generators |
| `experiments.py` | every table and figure in `results/` |
| `test_scda.py`, `test_recovery.py` | correctness of the state and merge; crash and restart |
| `audit.py` | checks of the assumptions behind the numbers (`results/audit.txt`) |
| `drift_experiments.py` | drift alarm and self-adjusting merging |
| `kernel.c`, `fast.py`, `fast_job.py`, `fast_experiments.py` | the expert mixture and its speed test |

## Method

**State.** With the RBF kernel replaced by 100 random Fourier feature pairs (so k(x,x) = 1 exactly,
as SCDA requires), a centre is `[w ; slack]` and every sample has its own slack axis. Distances need
only `w` (200 numbers), `s` = squared slack norm and the radius `r`: about 1.6 KB, whatever the
stream length.

**Exact cross-partition geometry.** All partitions start a micro-batch from the same ball `c0`.
Partition k ends at `c_k = beta_k c0 + (its own new samples)`. Sample axes are disjoint, so the
slack inner product of two local centres is exactly `beta_i beta_k s0`. All distances between local
balls are therefore exact, with no raw data exchanged.

**Enclosing merge and its guarantee.** For any convex weights, the ball with centre
`c = sum lambda_k c_k` and radius `R = max_k (|c - c_k| + r_k)` contains every local ball (triangle
inequality). Since any enclosing ball needs radius at least
`L = max(r_k, max_{i<k} (|c_i - c_k| + r_i + r_k)/2)`, the run reports the certificate `R/L`.
The weights are tightened by repeatedly moving toward the farthest ball (Badoiu-Clarkson).
The guarantee covers the local *balls*, not every raw sample: SCDA balls do not enclose all samples.

| Merge rule | Centre | Radius |
|---|---|---|
| `enclose` | minimum enclosing | enclosing (guaranteed) |
| `recentre` | minimum enclosing | weighted mean |
| `mean` (default) | sample-weighted mean | weighted mean |
| `recency` | later partitions count double | weighted |

| Partitioning | Each partition receives |
|---|---|
| `block` (default) | a contiguous time slice of the micro-batch |
| `rr` | every K-th record |
| `skew` | a range of feature 1 |

## Results

Prequential accuracy, single node, **our rebuild** of SCDA (`results/baselines.csv`):

| Stream | rows | majority | previous label | StreamSVM | SCDA-I | SCDA-II | SCDA-III |
|---|---|---|---|---|---|---|---|
| Electricity | 45,312 | .575 | .853 | .462 | .857 | .849 | .847 |
| Airlines | 539,383 | .555 | .581 | .432 | .584 | .576 | .578 |
| SEA | 100,000 | .643 | .551 | .643 | .993 | .992 | .994 |
| Hyperplane | 100,000 | .501 | .496 | .585 | .934 | .934 | .939 |

SCDA-III, 8 partitions, micro-batch 1000:

| Stream | sequential | `block` + `mean` | `rr` + `mean` | `block` + `enclose` |
|---|---|---|---|---|
| Electricity | .847 | .837 | .735 | .589 |
| Airlines | .578 | .578 | .551 | .548 |
| SEA | .994 | .990 | .991 | .923 |
| Hyperplane | .939 | .933 | .930 | .878 |

Findings:

1. **The guaranteed enclosing merge hurts accuracy.** It gives a tight ball (`R/L` at most about
   1.02), but a larger radius than the local balls. SCDA only learns from samples that change
   something relative to the ball, so an inflated ball suppresses updates. This is the
   "excessively large ball" problem the base paper sets out to fix, reintroduced by merging.
2. **Partitioning matters as much as the merge rule.** Contiguous time slices keep Electricity
   within about 1 point of sequential at 8 partitions (3.4 points at 16); interleaving loses 11.
   Merging itself adds little: over never merging, +2.4 points on Electricity, +1.0 on Hyperplane,
   +0.5 on SEA and +0.1 on Airlines (8 partitions).
3. **`recentre` and `recency` do not clearly beat the plain mean.**
4. Spark predictions matched the NumPy simulator on every Electricity row, and a run crashed
   mid-stream and restarted reproduced the same predictions.

Throughput of SCDA on Spark, records/s after the first micro-batch (`results/spark.csv`, one run
each; repeated runs differ by about 25%):

| Partitions | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Airlines, batch 10,000 | 5.3k | 6.2k | 6.2k | 6.2k | 5.5k |
| Airlines, batch 50,000 | 25.7k | 22.9k | 22.3k | 19.6k | 21.8k |
| SEA, batch 10,000 | 5.8k | 6.1k | 6.0k | 5.9k | 5.6k |

**Partitions do not make SCDA meaningfully faster here**: each record is cheap and Spark's cost per
micro-batch dominates. Earlier figures of about twice these rates for 2+ partitions were wrong
(Spark's `numInputRows` counted the range-repartitioned input twice).

## Drift alarm and self-adjusting merging (tried, did not help)

`./run.sh drift_experiments.py` (add `spark` for the cluster run).

- **Disagreement between partitions as a drift alarm** (`results/drift_detection.csv`) detected
  fewer drifts than the plain batch error rate: 17 against 41 of 45 on clean rotating concepts,
  1 against 33 with 10% label noise.
- **Merging 8 times per micro-batch after an alarm** (`results/adaptive.csv`) did not help reliably:
  always merging 8 times changed accuracy by -3.8 to +1.5 points, and on Spark it ran 2 to 4 times
  slower (`results/adaptive_spark.csv`).

## Expert mixture: better accuracy, and faster than one process on a long stream

`kernel.c`, `fast.py`, `fast_job.py`; `./run.sh test_fast.py`, `./run.sh fast_experiments.py [spark]`.

Each record is scored by eight experts, combined by Hedge weights: SCDA-III balls at three RBF
widths, a logistic learner on each of those feature sets, a linear logistic learner, and "same as
the previous label". Airlines also uses the airline, airport, flight and route columns, encoded as
the delay rate seen so far. The loop is in C, used by both the one-process and the Spark runs.
Merging averages the weights and adds the category counts exactly.

Accuracy on the last 90% of each stream (learning rates were chosen on the first 10%):

| Stream | previous label | SCDA-III (our rebuild) | mixture, 1 partition | mixture, 8 partitions |
|---|---|---|---|---|
| Airlines | .578 | .575 | .666 | .666 |
| Electricity | .855 | .851 | .868 | .862 |
| Hyperplane | .496 | .940 | .946 | .944 |
| SEA | .551 | .995 | .995 | .992 |

**How far this holds** (`results/audit.txt`):

- **Airlines: robust.** All 27 learning-rate settings scored .644 to .666 against SCDA's .575. With
  only the four numeric columns the mixture scores .615, so about half the gain is extra columns.
- **Electricity: small.** About 1 point; the worst setting (.853) only matches SCDA.
- **Synthetic streams: no gain on 8 partitions.** On five new seeds each, the mixture beat SCDA on
  0 of 5 SEA and 2 of 5 Hyperplane streams (means .992 v .994, and .930 v .929). On 1 partition it
  averaged .9955 v .9943 and .936 v .929.
- **SCDA contributes almost nothing to the mixture.** With its three experts muted, accuracy stays
  within 1 point everywhere. Do not credit the gain to SCDA.
- **Scaling.** `data.py` scales by the whole stream's minimum and maximum, a small look-ahead.
  Scaling by the first 10% only did not lower accuracy.
- **Design choices** (which experts and columns) were made after looking at these streams, so the
  real-data figures are somewhat optimistic.
- **Labels.** The mixture assumes each label arrives before the next record of the same partition.
  If labels only arrive after a whole micro-batch, these accuracies do not hold.

Speed on 2,000,000 Hyperplane records, micro-batch 500,000 (`results/fast_speed.csv`; median of 3
trials, clock covers reading, learning, merging and checkpointing):

| | one process | Spark 1 | Spark 2 | Spark 4 | Spark 8 | Spark 16 |
|---|---|---|---|---|---|---|
| records/s | 102k | 70k | 125k | 181k | 175k (122k to 233k) | 217k (216k to 294k) |

- With the same model and code, Spark is about 1.8 times faster than one process on 4 partitions
  and 2.1 times on 16.
- SCDA-III alone in one NumPy process does about 135k records/s on this stream (in memory, not
  reading files). Against that the lead is 1.3 to 1.6 times.
- **On this stream the mixture is no more accurate than SCDA** (.919 for both), so the speed and
  accuracy gains were not shown together.
- One machine only; no plain multiprocessing baseline was measured.

## Novelty: what can and cannot be claimed

Safe wording: *"To our knowledge SCDA has not been parallelised. We derive an exact constant-size
state and cross-partition geometry for it, show that a guaranteed enclosing merge defeats its drift
adaptation, and show that parameter averaging over time-contiguous partitions stays near
sequential accuracy up to 8 partitions."*

Do **not** claim the first merge per micro-batch, the first distributed MEB/SVM, or a new geometric
theorem. Cite:

- Herodotou et al., 2020, arXiv:2006.10104: local models merged per micro-batch in Spark, with drift.
- Lodi, Nanculef & Sartori, SDM 2010: distributed multi-class SVM with MEB core-sets.
- Notarstefano, 2017: distributed core-set consensus.
- Rai, Daume & Venkatasubramanian, 2009 (StreamSVM): streaming MEB, merging several balls.
- Fischer & Gartner, 2003; Nielsen & Nock, 2009: minimum enclosing ball of balls.

This rests on a quick search, not a systematic review; check papers citing SCDA on Google Scholar.

## Where this differs from the paper and the literature survey

- The paper states neither `C` nor the kernel. Both `C` and the RBF width were grid-searched on the
  first 10% of each stream (`results/params.json`), so that prefix is not unseen data.
- Its Eq. 8 is a squared distance. For the shrink step (Eq. 14) we implement the geometry of its
  figure: the centre moves away from the mirror point.
- SCDA-III is not the best variant here on Electricity or Airlines; SCDA-I is slightly ahead.
- On Electricity and Airlines, SCDA is no better than predicting the previous label. Say so.
- The original survey promises event-time watermarks and per-partition drift detection. Neither is
  built (the drift alarm runs on the driver). The reframed literature survey removes them.
- Memory: ball state is 1.6 KB; peak Python worker memory is recorded in `spark.csv`.
