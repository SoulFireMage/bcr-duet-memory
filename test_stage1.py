"""Section 5 tests. The reference test (section 6) is slow: about a few minutes with 10 workers."""
import numpy as np
import pytest

import stage1 as s1


def _small_problem(N=64, p=0.5, n=16, F=3, seed=7):
    W = s1.make_network(seed, N, p)
    rng = np.random.default_rng(seed)
    X = np.zeros((N, F))
    T = np.zeros((N, F))
    HM = np.zeros((N, F))
    CM = np.zeros((N, F), dtype=bool)
    for c in range(F):
        h, x, tgt = s1.make_fact(W, rng)
        X[:, c] = x
        T[h:h + 4, c] = tgt
        HM[h:h + 4, c] = 1.0
        CM[:, c] = s1.cluster_mask(N, h, n, "smart" if c % 2 == 0 else "random", rng)
    return W, X, T, HM, CM, rng


def test_gradient_matches_finite_differences():
    W, X, T, HM, CM, rng = _small_problem()
    cm = CM.astype(float)
    U = rng.standard_normal(X.shape) * 0.3 * cm
    V = rng.standard_normal(X.shape) * 0.3 * cm
    # A fixed earlier edit too, as used by the order test.
    U0 = rng.standard_normal(X.shape) * 0.2
    V0 = rng.standard_normal(X.shape) * 0.2
    fixed = ((U0, V0),)
    denom = (T ** 2 * HM).sum(0)
    _, _, gU, gV = s1.loss_grad(W, X, U, V, T, HM, denom, fixed=fixed)
    eps = 1e-6
    for P, G in ((U, gU), (V, gV)):
        fd = np.zeros_like(P)
        for i, c in zip(*np.nonzero(CM)):
            old = P[i, c]
            P[i, c] = old + eps
            lp = s1.loss_grad(W, X, U, V, T, HM, denom, fixed=fixed, need_grad=False)[0][c]
            P[i, c] = old - eps
            lm = s1.loss_grad(W, X, U, V, T, HM, denom, fixed=fixed, need_grad=False)[0][c]
            P[i, c] = old
            fd[i, c] = (lp - lm) / (2 * eps)
        g = G * CM
        rel = np.linalg.norm(g - fd) / np.linalg.norm(fd)
        assert rel < 1e-4, rel


@pytest.mark.parametrize("p", [0.3, 0.5, 0.8])
def test_wiring_matches_lam(p):
    N = 1024
    sizes = s1.sizes_for(N)
    acc = np.zeros(len(sizes))
    for seed in range(5):
        W2 = s1.make_network(seed, N, p) ** 2
        for k, n in enumerate(sizes):
            shares = []
            for b in range(0, N, n):
                rows = W2[b:b + n]
                inside = rows[:, b:b + n].sum()
                shares.append(1.0 - inside / rows.sum())
            acc[k] += np.mean(shares)
    acc /= 5
    diff = np.abs(acc - s1.lam(np.array(sizes), p, N))
    assert diff.max() < 0.03, diff


def test_edit_is_zero_outside_cluster():
    W, X, T, HM, CM, _ = _small_problem(F=4)
    U, V, ok, _, _ = s1.train_edits(W, X, T, HM, CM)
    assert ok.any()
    assert np.all(U[~CM] == 0.0)
    assert np.all(V[~CM] == 0.0)
    assert np.any(U[CM] != 0.0)


def test_same_seed_same_result():
    args = (0.5, 64, 1000, 4, [4, 8, 16])
    a = s1.run_network(args)["records"]
    b = s1.run_network(args)["records"]
    assert a == b


def test_order_test_runs():
    out = s1.run_order((0.5, 16, 1000, 2, 64))["records"]
    assert len(out) == 8
    for r in out:
        if r["success"]:
            assert r["order_diff"] >= 0


@pytest.mark.slow
def test_reference_numbers():
    s = s1.reference_check()
    assert s["passed"], s
