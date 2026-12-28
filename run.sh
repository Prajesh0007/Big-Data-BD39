#!/usr/bin/env bash
# Run inside WSL. Starts HDFS if needed, then runs a Python script of the project.
#   ./run.sh test_scda.py
#   ./run.sh spark_job.py --data sea --partitions 8 --batch 5000
#   ./run.sh experiments.py accuracy
set -e
cd "$(dirname "$0")"
export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-17-openjdk-amd64}"
export HADOOP_HOME="${HADOOP_HOME:-$HOME/hadoop}"
export PATH="$HADOOP_HOME/bin:$PATH"
export HADOOP_CONF_DIR="$HADOOP_HOME/etc/hadoop" # makes Spark use HDFS, not the local disk
export PYSPARK_PYTHON="$HOME/bd39-venv/bin/python"

if [ "$1" = spark_job.py ] || [ "$1" = test_recovery.py ] || [ "$2" = spark ]; then
  for d in namenode datanode; do
    jps | grep -qi " $d\$" || hdfs --daemon start "$d"
  done
  ready=
  for _ in $(seq 30); do # the namenode needs a few seconds before it accepts calls
    timeout 60 hdfs dfsadmin -safemode wait >/dev/null 2>&1 && ready=1 && break
    sleep 2
  done
  # after a crash damaged files can keep HDFS in safe mode for ever: say so instead of hanging
  [ -n "$ready" ] || { echo "HDFS is still in safe mode; check: hdfs fsck /" >&2; exit 1; }
fi
# scripts are named without their folder: ./run.sh test_scda.py
export PYTHONPATH="$PWD/src:$PWD/experiments${PYTHONPATH:+:$PYTHONPATH}"
script=$1
for d in src experiments tests report; do
  if [ -f "$d/$1" ]; then script="$d/$1"; fi
done
if [ $# -gt 0 ]; then shift; set -- "$script" "$@"; fi
exec "$PYSPARK_PYTHON" "$@"
