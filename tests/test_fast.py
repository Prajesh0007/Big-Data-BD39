"""Run: ./run.sh test_fast.py"""
import numpy as np

import fast
import scda

rng = np.random.default_rng(1)
X = rng.uniform(-1, 1, (3000, 3))
y = np.where(X[:, 0] + X[:, 1] > 0, 1, -1).astype(np.int8)
y[1500:] *= -1
cat = rng.integers(0, 5, (3000, 2)).astype(np.int32)

# the C ball is the Python SCDA-III, record for record
m = fast.Model(3, C=5.0, gammas=(0.5,), h=20)
state, _ = m.learn(m.new_state(), X, np.zeros((len(y), 0)), y)
rff = scda.RFF(3, 20, 0.5)
ball, _ = scda.process(scda.empty_ball(rff.dim), rff(X), y, 5.0, 3)
assert np.allclose(state["ball"][0, :40], ball["w"], atol=1e-8)
assert np.allclose(state["ball"][0, 40:], [ball["s"], ball["r"]], atol=1e-8)

m = fast.Model(3, cards=(5, 5), C=5.0, h=20)
seq, _ = fast.simulate(m, X, cat, y, K=1, batch=len(y))
chunked, _ = fast.simulate(m, X, cat, y, K=1, batch=137)
assert np.array_equal(seq, chunked), "one partition must not depend on the batch size"
pred, state = fast.simulate(m, X, cat, y, K=4, batch=200)
assert np.mean(pred == y) > 0.75, np.mean(pred == y)  # short stream with a label flip
assert state["count"][:5, 1].sum() == len(y), "category counts must merge exactly"
assert state["count"][:, 0].sum() == 2 * np.sum(y == 1)

# no leakage: a record's own label must not change its prediction
flipped = y.copy()
flipped[-1] *= -1
assert fast.simulate(m, X, cat, flipped, K=4, batch=200)[0][-1] == pred[-1]
print("all checks passed: acc", round(float(np.mean(pred == y)), 3))
