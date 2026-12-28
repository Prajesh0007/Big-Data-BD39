"""Expert mixture over SCDA balls, trained by the C loop in kernel.c.

State is a plain dict of arrays. Partitions start a micro-batch from the same state, and
merge() combines their results: weights are averaged, category counts are added exactly."""
import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np

import scda

HERE = Path(__file__).parent
H = 100  # random Fourier feature pairs per width
GAMMAS = (0.1, 0.5, 2.0)


def _library():
    """Compile kernel.c once per change. Plain gcc, no extra Python package."""
    so = Path.home() / ".cache" / "bd39" / f"kernel-{(HERE / 'kernel.c').stat().st_mtime_ns}.so"
    if not so.exists():
        so.parent.mkdir(parents=True, exist_ok=True)
        tmp = so.with_suffix(f".{np.random.randint(1e9)}")
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC",
                        str(HERE / "kernel.c"), "-o", str(tmp), "-lm"], check=True)
        tmp.replace(so)
    return ct.CDLL(str(so))


_P = ct.c_void_p


class _Job(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ("n", "f", "c", "h", "g")] + [
        (k, _P) for k in ("x", "cat", "y", "omega", "C")] + [
        (k, ct.c_double) for k in ("lr_rff", "lr_lin", "eta", "prior")] + [
        (k, _P) for k in ("ball", "beta", "logit", "linear", "hedge", "count", "last", "pred", "votes")]


_lib = None


class Model:
    """Fixed settings: feature layout, random features and learning rates."""

    def __init__(self, n_numeric, cards=(), C=10.0, lr_rff=0.5, lr_lin=0.05, eta=0.2,
                 gammas=GAMMAS, h=H, prior=20.0):
        self.f, self.c, self.h, self.g = n_numeric, len(cards), h, len(gammas)
        self.offsets = np.concatenate([[0], np.cumsum(cards)])[:-1].astype(np.int32)
        self.table = int(sum(cards))
        self.d = self.f + self.c
        self.omega = np.ascontiguousarray(
            np.stack([scda.RFF(self.d, h, g).omega.T for g in gammas]))  # g x h x d
        self.C = np.full(self.g, float(C))
        self.lr_rff, self.lr_lin, self.eta, self.prior = lr_rff, lr_lin, eta, prior

    def new_state(self):
        g, dim = self.g, 2 * self.h
        return {
            "ball": np.zeros((g, dim + 2)), "beta": np.ones(g), "logit": np.zeros((g, dim + 1)),
            "linear": np.zeros(self.d + 1), "hedge": np.zeros(2 * g + 2),
            "count": np.zeros((max(self.table, 1), 2)), "last": np.zeros(1, np.int32),
        }

    def learn(self, state, X, cat, y, votes=None):
        """Test-then-train on the records in order. Returns (new state, predictions)."""
        global _lib
        _lib = _lib or _library()
        state = {k: np.array(v, order="C") for k, v in state.items()}  # the C loop writes in place
        x = np.ascontiguousarray(X, np.float64)
        codes = np.ascontiguousarray(cat, np.int32) + self.offsets if self.c else np.zeros(0, np.int32)
        codes = np.ascontiguousarray(codes, np.int32)
        y = np.ascontiguousarray(y, np.int8)
        pred = np.empty(len(y), np.int8)
        job = _Job(len(y), self.f, self.c, self.h, self.g)
        for name, array in [("x", x), ("cat", codes), ("y", y), ("omega", self.omega), ("C", self.C),
                            ("pred", pred), *state.items()]:
            setattr(job, name, array.ctypes.data)
        if votes is not None:
            job.votes = votes.ctypes.data
        job.lr_rff, job.lr_lin, job.eta, job.prior = self.lr_rff, self.lr_lin, self.eta, self.prior
        _lib.run(ct.byref(job))
        return state, pred

    def merge(self, start, states, counts):
        """Combine the states of partitions that all began from `start` (in time order)."""
        if len(states) == 1:
            return states[0]
        lam = np.asarray(counts, float) / np.sum(counts)
        out = {k: np.tensordot(lam, np.stack([s[k] for s in states]), 1)
               for k in ("ball", "logit", "linear", "hedge")}
        dim = 2 * self.h
        for e in range(self.g):  # slack norm from the exact cross-partition inner products
            beta = np.array([s["beta"][e] for s in states])
            S = np.outer(beta, beta) * start["ball"][e, dim]
            np.fill_diagonal(S, [s["ball"][e, dim] for s in states])
            out["ball"][e, dim] = lam @ S @ lam
        out["beta"] = np.ones(self.g)
        out["count"] = start["count"] + sum(s["count"] - start["count"] for s in states)  # exact
        out["last"] = states[-1]["last"].copy()
        return out


def simulate(model, X, cat, y, K=1, batch=10_000):
    """Micro-batches of K contiguous time slices, without Spark. K=1 is sequential."""
    state = model.new_state()
    pred = np.empty(len(y), np.int8)
    for lo in range(0, len(y), batch):
        n = len(y[lo : lo + batch])
        edges = [lo + -(-k * n // K) for k in range(K + 1)]  # same split as scda.assign "block"
        parts, counts = [], []
        for a, b in zip(edges, edges[1:]):
            if b > a:
                new, pred[a:b] = model.learn(state, X[a:b], cat[a:b], y[a:b])
                parts.append(new)
                counts.append(b - a)
        state = model.merge(state, parts, counts)
    return pred, state
