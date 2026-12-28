"""The four streams as (X scaled to [-1, 1], y in {-1, +1}). Run `python data.py` once to download."""
import json
import urllib.request
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parents[1] / "data"
OPENML = {"electricity": 151, "airlines": 1169}
# numeric columns only, as in the base paper ("symbolic features were excluded")
COLUMNS = {
    "electricity": (["date", "day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"], "class", "UP"),
    "airlines": (["Flight", "DayOfWeek", "Time", "Length"], "Delay", "1"),
}
NAMES = ["electricity", "airlines", "sea", "hyperplane"]


def download(name):
    path = DIR / f"{name}.arff"
    if not path.exists():
        DIR.mkdir(exist_ok=True)
        with urllib.request.urlopen(f"https://www.openml.org/api/v1/json/data/{OPENML[name]}") as r:
            url = json.load(r)["data_set_description"]["url"]
        urllib.request.urlretrieve(url, path)
    return path


def read_arff(name):
    header, rows = [], []
    with open(download(name), encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.lower().startswith("@attribute"):
                header.append(line.split()[1].strip("'\""))
            elif line.lower().startswith("@data"):
                break
        for line in f:
            if line.strip() and not line.startswith("%"):
                rows.append(line.strip().split(","))
    cols, target, positive = COLUMNS[name]
    at = [header.index(c) for c in cols]
    t = header.index(target)
    X = np.array([[float(r[i].strip(" '")) for i in at] for r in rows])
    y = np.array([1 if r[t].strip(" '") == positive else -1 for r in rows], dtype=np.int8)
    return X, y


def sea(n=100_000, seed=0):
    """SEA concepts: sudden drift of the threshold every n/4 samples."""
    X = np.random.default_rng(seed).uniform(0, 10, (n, 3))
    theta = np.array([8.0, 9.0, 7.0, 9.5])[np.arange(n) * 4 // n]
    return X, np.where(X[:, 0] + X[:, 1] <= theta, 1, -1).astype(np.int8)


def hyperplane(n=100_000, d=10, drift=0.001, seed=0):
    """Rotating hyperplane: incremental drift on two weights."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, d))
    w0 = rng.uniform(0, 1, d)
    W = np.tile(w0, (n, 1))
    phase = np.arange(n) * drift
    for j in (0, 1):
        W[:, j] = np.abs((w0[j] + phase) % 2 - 1)  # bounces between 0 and 1
    return X, np.where((W * X).sum(1) >= W.sum(1) / 2, 1, -1).astype(np.int8)


def categorical(name):
    """Integer codes of the symbolic columns (only Airlines has any). Returns (codes, sizes)."""
    if name != "airlines":
        return None, ()
    text = download(name).read_text(encoding="utf-8", errors="replace")
    head, body = text.split("@data", 1) if "@data" in text else text.split("@DATA", 1)
    names = [l.split()[1].strip("'\"") for l in head.splitlines() if l.lower().startswith("@attribute")]
    rows = [l.split(",") for l in body.splitlines() if l.strip() and not l.startswith("%")]
    column = {c: np.array([r[names.index(c)].strip(" '") for r in rows])
              for c in ("Airline", "AirportFrom", "AirportTo", "Flight")}
    column["route"] = np.char.add(column["AirportFrom"], column["AirportTo"])
    coded = [np.unique(v, return_inverse=True) for v in column.values()]
    return np.stack([c for _, c in coded], 1).astype(np.int32), tuple(len(u) for u, _ in coded)


def load(name, limit=None):
    X, y = sea() if name == "sea" else hyperplane() if name == "hyperplane" else read_arff(name)
    lo, hi = X.min(0), X.max(0)
    X = 2 * (X - lo) / np.where(hi > lo, hi - lo, 1) - 1
    return X[:limit], y[:limit]


if __name__ == "__main__":
    for name in NAMES:
        X, y = load(name)
        assert len(X) == len(y) and np.abs(X).max() <= 1 and 0.2 < np.mean(y == 1) < 0.8
        print(f"{name:12s} rows={len(y):7d} features={X.shape[1]} positive={np.mean(y == 1):.3f}")
