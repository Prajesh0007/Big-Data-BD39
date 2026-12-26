#!/usr/bin/env bash
# One-time setup inside WSL: private Python 3.11 + PySpark 3.5 in ~/bd39-venv (no sudo).
set -e
UV="$HOME/.local/uv/uv"
[ -x "$UV" ] || curl -LsSf https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$HOME/.local/uv" sh
[ -d "$HOME/bd39-venv" ] || "$UV" venv --python 3.11 "$HOME/bd39-venv"
"$UV" pip install --python "$HOME/bd39-venv/bin/python" "pyspark==3.5.*" "numpy<3" "pandas<3" pyarrow matplotlib
