"""SCDA (Hu et al. 2024) with a constant-size ball state, plus the merge of partition-local balls.

A centre is c = [w ; sum_j alpha_j e_j / sqrt(C)]. Every sample owns its own slack axis e_j, so
  |z - c|^2 = k + 1/C + |w|^2 + s/C - 2 y <w, phi(x)>     with  s = sum alpha_j^2,  k = 1.
(w, s, r) is therefore an exact state. `beta` records how much of the starting centre survives
the updates of one micro-batch, which gives the exact inner product between two local centres.
"""
import numpy as np

COEF = 0.999  # shrink factor, value suggested in the paper


class RFF:
    """Random Fourier features for the RBF kernel. cos/sin pairs make k(x, x) exactly 1,
    which SCDA's SVM <-> MEB equivalence requires."""

    def __init__(self, n_features, n_pairs=100, gamma=1.0, seed=0):
        rng = np.random.default_rng(seed)
        self.omega = rng.normal(0.0, np.sqrt(2 * gamma), (n_features, n_pairs))
        self.dim = 2 * n_pairs

    def __call__(self, X):
        p = X @ self.omega
        return np.hstack([np.cos(p), np.sin(p)]) / np.sqrt(self.omega.shape[1])


def empty_ball(dim):
    return {"w": np.zeros(dim), "s": 0.0, "r": 0.0, "beta": 1.0}


def process(ball, Phi, y, C, variant):
    """Test-then-train over samples in order. Returns (new ball, predictions).
    variant: 1, 2, 3 = SCDA-I/II/III; 0 = StreamSVM (expand only)."""
    w, s, r, beta = ball["w"].copy(), ball["s"], ball["r"], 1.0
    pred = np.empty(len(y), dtype=np.int8)
    for i in range(len(y)):
        phi, yi = Phi[i], y[i]
        score = w @ phi
        pred[i] = 1 if score >= 0 else -1
        if s == 0.0:  # first sample: the ball is that point
            w, s, r, beta = yi * phi, 1.0, 0.0, 0.0
            continue
        base = 1.0 + 1.0 / C + w @ w + s / C
        m = yi * score
        d_real = np.sqrt(max(base - 2 * m, 0.0))
        d_mirror = np.sqrt(max(base + 2 * m, 0.0))
        # The new centre is (1 - a) * centre + a * (sign * y * phi, on this sample's slack axis).
        sign = 1
        if variant == 0:
            if d_real <= r:
                continue
            a, r = (1 - r / d_real) / 2, (d_real + r) / 2
        else:
            dmin, dmax = min(d_real, d_mirror), max(d_real, d_mirror)
            if dmin > r:  # both outside
                if d_real <= d_mirror or variant == 1:  # Eq. 10
                    a, r = (1 - r / d_real) / 2, (d_real + r) / 2
                else:
                    star = 4.0 / (dmax**2 + 4.0 - dmin**2)  # Eq. 11c
                    if variant == 2:
                        if r >= (2 * star - 1) * dmax:
                            a, r = (1 - r / dmax) / 2, (dmax + r) / 2
                        else:
                            a, r = 1 - star, r + (1 - star) * dmax
                    else:  # radius fixed
                        a = 1 - r / dmax if r >= star * dmax else 1 - star
            elif dmax > r and d_mirror < d_real:  # only the mirror inside: shrink, Eq. 14
                a = COEF / 2 + (COEF - 2) * r / (2 * dmin)
                r = COEF * (dmin + r) / 2
                sign = -1  # the centre moves along the line through the mirror point
            else:  # Eq. 13
                continue
        w = (1 - a) * w + (a * sign * yi) * phi
        s = (1 - a) ** 2 * s + a**2
        beta *= 1 - a
    return {"w": w, "s": s, "r": r, "beta": beta}, pred


def gram(balls, s0, C):
    """Exact inner products of local centres that all started the batch from a centre with slack s0."""
    W = np.stack([b["w"] for b in balls])
    beta = np.array([b["beta"] for b in balls])
    S = np.outer(beta, beta) * s0
    np.fill_diagonal(S, [b["s"] for b in balls])
    return W @ W.T + S / C, W, S


def enclose_weights(H, radii, iters=200):
    """Convex weights of a small ball containing every local ball. H is the Gram matrix of centres.
    Any weights give a valid enclosure (the radius is computed as the maximum); iterating toward
    the farthest ball (Badoiu-Clarkson) only tightens it. Returns (weights, radius)."""
    lam = np.full(len(radii), 1.0 / len(radii))
    best_lam, best_r = lam, np.inf
    for t in range(1, iters + 1):
        Hl = H @ lam
        reach = np.sqrt(np.maximum(lam @ Hl - 2 * Hl + np.diag(H), 0.0)) + radii
        far = int(np.argmax(reach))
        if reach[far] < best_r:
            best_lam, best_r = lam.copy(), float(reach[far])
        lam = lam * (1 - 1 / (t + 1))
        lam[far] += 1 / (t + 1)
    return best_lam, best_r


def merge(balls, s0, counts, C, rule):
    """Merge local balls into one. Returns (ball, info)."""
    if len(balls) == 1:
        return balls[0], {"gap": 1.0, "spread": 0.0}
    H, W, S = gram(balls, s0, C)
    radii = np.array([b["r"] for b in balls])
    counts = np.asarray(counts, float)
    norms = np.diag(H)
    dist = np.sqrt(np.maximum(norms[:, None] + norms[None, :] - 2 * H, 0))
    info = {"spread": float(dist[np.triu_indices(len(balls), 1)].mean())}  # disagreement
    if rule in ("enclose", "recentre"):
        lam, r = enclose_weights(H, radii)
        lower = max(radii.max(), ((dist + radii[:, None] + radii[None, :]) / 2)[~np.eye(len(radii), dtype=bool)].max())
        info["gap"] = r / lower if lower > 0 else 1.0  # certified: r <= gap * optimum
        if rule == "recentre":  # same centre, but do not let the radius inflate: SCDA only
            info["certified_radius"] = r  # learns from points that fall outside the ball
            r = float(counts @ radii / counts.sum())
    else:
        if rule == "mean":  # sample-count weighted averaging
            lam = counts
        elif rule == "recency":  # later partitions count double (they saw newer data under "block")
            lam = counts * 2.0 ** np.arange(len(balls))
        else:
            raise ValueError(f"unknown merge rule {rule}")
        lam = lam / lam.sum()
        r = float(lam @ radii)
    return {"w": lam @ W, "s": float(lam @ S @ lam), "r": float(r), "beta": 1.0}, info


def assign(X, K, how):
    """Partition id per row of a micro-batch. 'rr' = interleaved, 'block' = contiguous time
    slices, 'skew' = by range of feature 1 (partitions see different distributions)."""
    n = len(X)
    if how == "rr":
        return np.arange(n) % K
    if how == "block":
        return np.arange(n) * K // n
    rank = np.argsort(np.argsort(X[:, 1], kind="stable"), kind="stable")  # feature 0 is the date in Electricity
    return rank * K // n


def slots(pos, n, m, K):
    """(round, partition) of the pos-th record when a micro-batch of n records is learnt in m
    merge rounds of K contiguous time slices. m = 1 is assign(..., "block")."""
    return np.divmod(pos * (m * K) // n, K)


def controller():
    return {"m": 1, "history": [], "alarm": False}


def control(state, value, n, rounds, signal, z=3.0, warmup=5, window=20):
    """Drift alarm and merge frequency. `value` is this micro-batch's error rate or disagreement.
    An alarm (value far above its recent level) switches to `rounds` merges per micro-batch; each
    calm micro-batch halves that again. Only past batches decide, so test-then-train holds."""
    history = state["history"]
    alarm = False
    if len(history) >= warmup:
        mean, std = np.mean(history), np.std(history)
        # do not let a very quiet history make sampling noise look like drift
        floor = np.sqrt(mean * (1 - mean) / n) if signal == "error" else 0.05 * mean
        alarm = bool(value > mean + z * max(std, floor, 1e-12))
    history = [] if alarm else [*history, float(value)][-window:]
    return {"m": rounds if alarm else max(1, state["m"] // 2), "history": history, "alarm": alarm}


def simulate(X, y, rff, C=10.0, variant=3, K=1, batch=1000, rule="mean", how="block",
             rounds=1, signal="error"):
    """The micro-batch algorithm without Spark. K=1 is exactly sequential SCDA.
    rounds > 1 turns on the drift alarm (signal: "error" or "spread")."""
    if rounds > 1 and how != "block":
        raise ValueError("self-adjusting rounds need block partitioning")
    ball, ctl = empty_ball(rff.dim), controller()
    pred = np.empty(len(y), dtype=np.int8)
    radii, gaps, alarms, merges = [], [], [], 0
    for b, lo in enumerate(range(0, len(y), batch)):
        Xb, yb = X[lo : lo + batch], y[lo : lo + batch]
        n, m = len(yb), ctl["m"]
        if m == 1:
            rnd, pid = np.zeros(n, int), assign(Xb, K, how)
        else:
            rnd, pid = slots(np.arange(n), n, m, K)
        spreads = []
        for j in range(m):
            locals_, counts = [], []
            for k in range(K):
                idx = np.flatnonzero((rnd == j) & (pid == k))
                if not len(idx):
                    continue
                new, p = process(ball, rff(Xb[idx]), yb[idx], C, variant)
                pred[lo + idx] = p
                locals_.append(new)
                counts.append(len(idx))
            if not locals_:
                continue
            ball, info = merge(locals_, ball["s"], counts, C, rule)
            merges += 1
            spreads.append(info["spread"])
            gaps.append(info.get("gap", np.nan))
        radii.append(ball["r"])
        if rounds > 1:
            value = np.mean(pred[lo : lo + n] != yb) if signal == "error" else np.mean(spreads)
            ctl = control(ctl, value, n, rounds, signal)
            if ctl["alarm"]:
                alarms.append(b)
    return {"pred": pred, "acc": float(np.mean(pred == y)), "radius": radii, "gap": gaps, "ball": ball,
            "alarms": alarms, "merges": merges}
