"""Run: python test_scda.py"""
import numpy as np

import scda
from scda import RFF, empty_ball, gram, merge, process, simulate

rng = np.random.default_rng(1)
X = rng.uniform(-1, 1, (600, 3))
y = np.where(X[:, 0] + X[:, 1] > 0, 1, -1)
y[300:] *= -1  # sudden drift
rff = RFF(3, n_pairs=20)
C = 5.0

# k(x, x) = 1, required by the MEB equivalence
assert np.allclose(np.linalg.norm(rff(X), axis=1), 1)


def explicit(ball0, Phi, ys, ids, n, variant):
    """Brute force: carry the full alpha vector (one slack axis per sample) next to the compact state."""
    ball, alpha = dict(ball0), ball0["alpha"].copy()
    for phi, yi, j in zip(Phi, ys, ids):
        before = dict(ball)
        ball, _ = process(before, phi[None], [yi], C, variant)
        if before["s"] == 0:
            alpha = np.zeros(n)
            alpha[j] = 1
        else:
            keep = ball["beta"]  # process() resets beta on every call, so this is (1 - a)
            alpha = keep * alpha
            alpha[j] += 1 - keep
    ball["alpha"] = alpha
    ball["beta"] = np.nan
    return ball


for variant in (1, 2, 3):
    n, K = 400, 4
    Phi = rff(X[:n])
    start = empty_ball(rff.dim) | {"alpha": np.zeros(n)}
    glob = explicit(start, Phi[:80], y[:80], range(80), n, variant)
    locals_ = []
    for k in range(K):
        idx = np.arange(80 + k, n, K)
        compact, _ = process(glob, Phi[idx], y[idx], C, variant)
        full = explicit(glob, Phi[idx], y[idx], idx, n, variant)
        assert np.allclose(compact["w"], full["w"]) and np.isclose(compact["r"], full["r"])
        assert np.isclose(compact["s"], np.sum(full["alpha"] ** 2))  # compact state is exact
        locals_.append(compact | {"alpha": full["alpha"]})
    centres = np.stack([np.concatenate([b["w"], b["alpha"] / np.sqrt(C)]) for b in locals_])
    H = gram(locals_, glob["s"], C)[0]
    assert np.allclose(H, centres @ centres.T)  # cross-partition geometry is exact

    merged, info = merge(locals_, glob["s"], [80] * K, C, "enclose")
    lam = np.linalg.lstsq(np.stack([b["w"] for b in locals_]).T, merged["w"], rcond=None)[0]
    centre = lam @ centres
    for c_k, b in zip(centres, locals_):  # guarantee: every local ball is inside the merged ball
        assert np.linalg.norm(centre - c_k) + b["r"] <= merged["r"] + 1e-8
    assert 1 - 1e-9 <= info["gap"] < 1.5, info

    # one partition is exactly sequential SCDA, whatever the micro-batch size
    a = simulate(X, y, rff, C, variant, K=1, batch=37)
    _, seq = process(empty_ball(rff.dim), rff(X), y, C, variant)
    assert np.array_equal(a["pred"], seq)
    assert a["acc"] > 0.7, (variant, a["acc"])

for rule in ("enclose", "recentre", "mean", "recency"):
    for how in ("rr", "block", "skew"):
        out = simulate(X, y, rff, C, 3, K=4, batch=100, rule=rule, how=how)
        assert np.isfinite(out["ball"]["w"]).all() and len(out["pred"]) == len(y)
        assert set(np.unique(out["pred"])) <= {-1, 1}
        print(f"{rule:8s} {how:5s} acc={out['acc']:.3f}")
# rounds: m = 1 is plain block partitioning, and the alarm fires on a jump but not on noise
n, m, K = 103, 4, 3
assert np.array_equal(scda.slots(np.arange(n), n, 1, K)[1], scda.assign(np.zeros((n, 2)), K, "block"))
rnd, pid = scda.slots(np.arange(n), n, m, K)
assert np.all(np.diff(rnd * K + pid) >= 0) and rnd.max() == m - 1 and pid.max() == K - 1
state = scda.controller()
for value in (0.10, 0.11, 0.09, 0.10, 0.11, 0.10):
    state = scda.control(state, value, 1000, 8, "error")
    assert not state["alarm"] and state["m"] == 1
state = scda.control(state, 0.40, 1000, 8, "error")
assert state["alarm"] and state["m"] == 8
assert [(state := scda.control(state, 0.1, 1000, 8, "error"))["m"] for _ in range(4)] == [4, 2, 1, 1]
out = simulate(X, y, rff, C, 3, K=4, batch=40, rounds=4)
assert out["alarms"] and out["merges"] > len(out["radius"])  # the label flip at 300 raises it
print("all checks passed")
