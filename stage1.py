"""Stage 1: does the best cluster size move with the wiring?

See theory/STAGE1_BRIEF.md. Usage:
    python stage1.py reference   # section 6 check (p = 0.5 only)
    python stage1.py main        # section 7 main run + section 8 order test
    python stage1.py analyse     # floors, ceilings, slopes, verdict, figure
"""
import os

# Section 3.6: one BLAS thread per process, set before numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import json
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "logs")
WORKERS = 10
STEPS = 8
LR, B1, B2, EPS = 0.03, 0.9, 0.99, 1e-8
MAX_ITERS = 300
SUCCESS_ERR = 0.02
DISCARD_ERR = 0.1
N_DAMAGE = 64
N_FACTS = 24
SEEDS = list(range(1000, 1010))
P_VALUES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
FLOOR_LEAK = 0.30
CEIL_DAMAGE = 0.03
MIN_SUCCESS = 0.75

# Section 7.3: fixed predictions.
PREDICTED = {
    (1024, "floor"): dict(zip(P_VALUES, [18, 27, 44, 74, 128, 212])),
    (1024, "ceiling"): dict(zip(P_VALUES, [35, 55, 92, 154, 249, 369])),
    (512, "floor"): dict(zip(P_VALUES, [16, 24, 35, 55, 85, 127])),
    (512, "ceiling"): dict(zip(P_VALUES, [18, 25, 38, 59, 91, 135])),
}

# Section 6: reference numbers (p = 0.5).
REFERENCE = {
    512: {
        "sizes": [4, 8, 16, 32, 64, 128, 256],
        ("smart", "leak"): [0.652, 0.559, 0.453, 0.318, 0.217, 0.119, 0.046],
        ("random", "leak"): [0.652, 0.742, 0.746, 0.716, 0.651, 0.553, 0.366],
        ("smart", "damage"): [0.0044, 0.0077, 0.0127, 0.0262, 0.0433, 0.0835, 0.1689],
        ("random", "damage"): [0.0044, 0.0093, 0.0169, 0.0307, 0.0431, 0.0633, 0.1235],
    },
    1024: {
        "sizes": [4, 8, 16, 32, 64, 128, 256, 512],
        ("smart", "leak"): [0.647, 0.560, 0.462, 0.357, 0.240, 0.150, 0.078, 0.030],
        ("random", "leak"): [0.647, 0.757, 0.760, 0.748, 0.721, 0.664, 0.566, 0.350],
        ("smart", "damage"): [0.0018, 0.0034, 0.0059, 0.0141, 0.0216, 0.0386, 0.0657, 0.1956],
        ("random", "damage"): [0.0018, 0.0049, 0.0100, 0.0143, 0.0208, 0.0292, 0.0620, 0.1895],
    },
}


# ---------------------------------------------------------------- network

def block_sizes(N):
    """m[i, j] = size of the smallest aligned block that holds i and j (1 on the diagonal)."""
    idx = np.arange(N)
    x = idx[:, None] ^ idx[None, :]
    lvl = np.zeros((N, N), dtype=np.int64)
    b = 0
    while (1 << b) < N:
        lvl[x >= (1 << b)] = b + 1
        b += 1
    return (1 << lvl).astype(np.int64)


def level_shares(N, p):
    ks = 2 ** np.arange(1, int(np.log2(N)) + 1)
    w = ks.astype(float) ** (p - 1)
    return dict(zip(ks.tolist(), (w / w.sum()).tolist()))


def lam(n, p, N):
    n = np.asarray(n, dtype=float)
    return (n ** (p - 1) - N ** (p - 1)) / (1 - N ** (p - 1))


def make_network(seed, N, p):
    """The same standard normals for every p (one seed, one N); only the scale changes."""
    rng = np.random.default_rng([seed, N, 1])
    Z = rng.standard_normal((N, N))
    M = block_sizes(N)
    sh = level_shares(N, p)
    var = np.zeros((N, N))
    for m, s in sh.items():
        var[M == m] = s / (m / 2)
    W = Z * np.sqrt(var)
    np.fill_diagonal(W, 0.0)
    return W


# ---------------------------------------------------------------- dynamics

def _lowrank(terms, H):
    out = 0.0
    for U, V in terms:
        out = out + U * (V * H).sum(0)
    return out


def forward(W, X, fixed=(), keep=False):
    """H <- tanh(W H + sum_k U_k (V_k . H) + X), 8 times. Columns are independent."""
    H = np.zeros_like(X)
    Hs = [H]
    for _ in range(STEPS):
        A = W @ H + X
        if fixed:
            A = A + _lowrank(fixed, H)
        H = np.tanh(A)
        if keep:
            Hs.append(H)
    return Hs if keep else H


def loss_grad(W, X, U, V, T, homemask, denom, fixed=(), need_grad=True):
    """Relative error on the home block, and its gradient for U and V (back through all 8 steps)."""
    H = np.zeros_like(X)
    Hs, Ss = [H], []
    for _ in range(STEPS):
        s = (V * H).sum(0)
        A = W @ H + X + U * s
        if fixed:
            A = A + _lowrank(fixed, H)
        H = np.tanh(A)
        Hs.append(H)
        Ss.append(s)
    r = (H - T) * homemask
    loss = (r ** 2).sum(0) / denom
    if not need_grad:
        return loss, H
    dH = 2.0 * r / denom
    gU = np.zeros_like(U)
    gV = np.zeros_like(V)
    WT = W.T
    for t in range(STEPS - 1, -1, -1):
        dA = dH * (1.0 - Hs[t + 1] ** 2)
        gU += dA * Ss[t]
        c = (U * dA).sum(0)
        gV += Hs[t] * c
        if t > 0:
            dH = WT @ dA + V * c
            for U0, V0 in fixed:
                dH = dH + V0 * (U0 * dA).sum(0)
    return loss, H, gU, gV


def train_edits(W, X, T, homemask, cmask, fixed=()):
    """Section 4.5, many independent edits at once (one per column).

    X, T, homemask, cmask: N x F. fixed: earlier rank-1 edits per column.
    Returns U, V (N x F), success (F,), iterations (F,), final output (N x F).
    """
    N, F = X.shape
    cm = cmask.astype(float)
    denom = (T ** 2 * homemask).sum(0)
    Hs = forward(W, X, fixed=fixed, keep=True)
    V = np.mean(Hs[1:], axis=0) * cm
    V = V / np.linalg.norm(V, axis=0, keepdims=True)
    U = np.zeros((N, F))
    mU, vU, mV, vV = (np.zeros((N, F)) for _ in range(4))
    success = np.zeros(F, dtype=bool)
    iters = np.full(F, MAX_ITERS)
    out = np.zeros((N, F))
    active = np.arange(F)
    for it in range(MAX_ITERS + 1):
        a = active
        fx = tuple((U0[:, a], V0[:, a]) for U0, V0 in fixed)
        loss, H, gU, gV = loss_grad(W, X[:, a], U[:, a], V[:, a], T[:, a],
                                    homemask[:, a], denom[a], fixed=fx)
        done = loss < SUCCESS_ERR
        if it == MAX_ITERS:
            done = np.ones_like(done)
        if done.any():
            fin = a[done]
            success[fin] = loss[done] < SUCCESS_ERR
            iters[fin] = it
            out[:, fin] = H[:, done]
        keep = ~done
        if not keep.any():
            break
        a = a[keep]
        gU = gU[:, keep] * cm[:, a]
        gV = gV[:, keep] * cm[:, a]
        k = it + 1
        for P, G, M1, M2 in ((U, gU, mU, vU), (V, gV, mV, vV)):
            M1[:, a] = B1 * M1[:, a] + (1 - B1) * G
            M2[:, a] = B2 * M2[:, a] + (1 - B2) * G ** 2
            mh = M1[:, a] / (1 - B1 ** k)
            vh = M2[:, a] / (1 - B2 ** k)
            P[:, a] -= LR * mh / (np.sqrt(vh) + EPS)
        active = a
    return U, V, success, iters, out


# ---------------------------------------------------------------- facts

def make_fact(W, rng, home=None):
    """Section 4.3. Returns (home, x (N,), target (4,)). Discards easy facts."""
    N = W.shape[0]
    while True:
        h = int(rng.integers(N // 4)) * 4 if home is None else home
        x = np.zeros(N)
        x[h:h + 4] = 1.5 * rng.standard_normal(4)
        o = forward(W, x[:, None])[h:h + 4, 0]
        tgt = np.clip(o + rng.choice([-0.5, 0.5], size=4), -0.9, 0.9)
        rel = ((o - tgt) ** 2).sum() / (tgt ** 2).sum()
        if rel >= DISCARD_ERR:
            return h, x, tgt


def make_inputs(N, rng, count):
    """Section 4.3 steps 1 and 2 only (damage inputs)."""
    X = np.zeros((N, count))
    for c in range(count):
        h = int(rng.integers(N // 4)) * 4
        X[h:h + 4, c] = 1.5 * rng.standard_normal(4)
    return X


def cluster_mask(N, home, n, kind, rng=None):
    m = np.zeros(N, dtype=bool)
    if kind == "smart":
        s = (home // n) * n
        m[s:s + n] = True
    else:
        m[home:home + 4] = True
        others = np.setdiff1d(np.arange(N), np.arange(home, home + 4))
        m[rng.choice(others, size=n - 4, replace=False)] = True
    return m


def damage_and_out(W, Xd, U, V, out0, chunk=8):
    """Damage for each edit column of U, V on the shared damage inputs Xd."""
    N, D = Xd.shape
    F = U.shape[1]
    den = (out0 ** 2).sum()
    dmg = np.zeros(F)
    for s in range(0, F, chunk):
        cols = range(s, min(F, s + chunk))
        k = len(cols)
        Xb = np.tile(Xd, (1, k))
        Ub = np.repeat(U[:, cols], D, axis=1)
        Vb = np.repeat(V[:, cols], D, axis=1)
        Hb = forward(W, Xb, fixed=((Ub, Vb),))
        diff = Hb - np.tile(out0, (1, k))
        dmg[s:s + k] = (diff ** 2).reshape(N, k, D).sum(axis=(0, 2)) / den
    return dmg


# ---------------------------------------------------------------- one network

def sizes_for(N):
    out, n = [], 4
    while n <= N // 2:
        out.append(n)
        n *= 2
    return out


def run_network(args):
    """All sizes and both cluster types for one (p, N, seed). Returns result records."""
    p, N, seed = args[:3]
    n_facts = args[3] if len(args) > 3 else N_FACTS
    sizes = args[4] if len(args) > 4 else sizes_for(N)
    t0 = time.time()
    W = make_network(seed, N, p)
    frng = np.random.default_rng([seed, N, 2])
    facts = [make_fact(W, frng) for _ in range(n_facts)]
    Xd = make_inputs(N, np.random.default_rng([seed, N, 3]), N_DAMAGE)
    out0d = forward(W, Xd)

    cols = []  # (n, kind, fact index)
    for n in sizes:
        for kind in ("smart", "random"):
            for f in range(n_facts):
                cols.append((n, kind, f))
    F = len(cols)
    X = np.zeros((N, F))
    T = np.zeros((N, F))
    HM = np.zeros((N, F))
    CM = np.zeros((N, F), dtype=bool)
    for c, (n, kind, f) in enumerate(cols):
        h, x, tgt = facts[f]
        X[:, c] = x
        T[h:h + 4, c] = tgt
        HM[h:h + 4, c] = 1.0
        crng = np.random.default_rng([seed, N, 4, n, f])
        CM[:, c] = cluster_mask(N, h, n, kind, crng)

    U, V, ok, iters, out = train_edits(W, X, T, HM, CM)
    out0 = forward(W, X)
    delta2 = (out - out0) ** 2
    leak = (delta2 * ~CM).sum(0) / delta2.sum(0)
    dmg = np.full(F, np.nan)
    idx = np.where(ok)[0]
    if len(idx):
        dmg[idx] = damage_and_out(W, Xd, U[:, idx], V[:, idx], out0d)

    recs = []
    for n in sizes:
        for kind in ("smart", "random"):
            sel = [c for c, k in enumerate(cols) if k[0] == n and k[1] == kind]
            sel = np.array(sel)
            good = sel[ok[sel]]
            recs.append(dict(
                seed=seed, p=p, N=N, n=n, cluster=kind,
                success_rate=float(ok[sel].mean()),
                median_leak=float(np.median(leak[good])) if len(good) else None,
                median_damage=float(np.median(dmg[good])) if len(good) else None,
                median_iters=float(np.median(iters[sel])),
                leaks=[round(float(v), 5) for v in leak[good]],
                damages=[float("%.5g" % v) for v in dmg[good]],
            ))
    return dict(records=recs, seconds=time.time() - t0, p=p, N=N, seed=seed)


# ---------------------------------------------------------------- order test

def run_order(args):
    """Section 8 for one (p, n, seed) at N = 512."""
    p, n, seed = args[:3]
    n_pairs = args[3] if len(args) > 3 else 12
    N = args[4] if len(args) > 4 else 512
    t0 = time.time()
    W = make_network(seed, N, p)
    rng = np.random.default_rng([seed, N, 5, n])
    Xd = make_inputs(N, np.random.default_rng([seed, N, 3]), N_DAMAGE)

    pairs = []  # (pair type, cluster kind, (hA, xA, tA, cA), (hB, xB, tB, cB))
    for ptype in ("near", "far"):
        for _ in range(n_pairs):
            if ptype == "near":
                hA = int(rng.integers(N // 8)) * 8
                hB = hA + 4
            else:
                hA = int(rng.integers(N // 8)) * 4
                hB = hA + N // 2
            fa = make_fact(W, rng, home=hA)
            fb = make_fact(W, rng, home=hB)
            for kind in ("smart", "random"):
                ca = cluster_mask(N, hA, n, kind, rng)
                cb = cluster_mask(N, hB, n, kind, rng)
                pairs.append((ptype, kind, fa + (ca,), fb + (cb,)))
    P = len(pairs)

    def cols(facts):
        X = np.zeros((N, len(facts)))
        T = np.zeros_like(X)
        HM = np.zeros_like(X)
        CM = np.zeros((N, len(facts)), dtype=bool)
        for c, (h, x, tgt, cm) in enumerate(facts):
            X[:, c] = x
            T[h:h + 4, c] = tgt
            HM[h:h + 4, c] = 1.0
            CM[:, c] = cm
        return X, T, HM, CM

    # Step 1: first edits from the unedited network. Columns 0..P-1 = A, P..2P-1 = B.
    first = [pr[2] for pr in pairs] + [pr[3] for pr in pairs]
    X1, T1, H1, C1 = cols(first)
    U1, V1, ok1, _, _ = train_edits(W, X1, T1, H1, C1)
    # Step 2: second edits on the network that holds the first edit.
    second = [pr[3] for pr in pairs] + [pr[2] for pr in pairs]  # B after A, A after B
    X2, T2, H2, C2 = cols(second)
    U2, V2, ok2, _, _ = train_edits(W, X2, T2, H2, C2, fixed=((U1, V1),))

    recs = []
    for i, (ptype, kind, fa, fb) in enumerate(pairs):
        good = ok1[i] and ok1[P + i] and ok2[i] and ok2[P + i]
        od = None
        if good:
            Xe = np.concatenate([Xd, fa[1][:, None], fb[1][:, None]], axis=1)
            D = Xe.shape[1]
            o0 = forward(W, Xe)
            # AB: A (col i of step 1) then B (col i of step 2). BA: B (col P+i) then A (col P+i).
            ab = ((np.repeat(U1[:, [i]], D, 1), np.repeat(V1[:, [i]], D, 1)),
                  (np.repeat(U2[:, [i]], D, 1), np.repeat(V2[:, [i]], D, 1)))
            ba = ((np.repeat(U1[:, [P + i]], D, 1), np.repeat(V1[:, [P + i]], D, 1)),
                  (np.repeat(U2[:, [P + i]], D, 1), np.repeat(V2[:, [P + i]], D, 1)))
            oab = forward(W, Xe, fixed=ab)
            oba = forward(W, Xe, fixed=ba)
            od = float(2 * ((oab - oba) ** 2).sum()
                       / (((oab - o0) ** 2).sum() + ((oba - o0) ** 2).sum()))
        recs.append(dict(seed=seed, p=p, N=N, n=n, pair=ptype, cluster=kind,
                         success=bool(good), order_diff=od))
    return dict(records=recs, seconds=time.time() - t0, p=p, n=n, seed=seed)


# ---------------------------------------------------------------- utilities

def git_commit():
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                           text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "stage1.py"], cwd=HERE,
                               capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def log(msg, name="run.log"):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, name), "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%H:%M:%S ") + msg + "\n")


def run_pool(fn, tasks, logname):
    out = []
    with Pool(WORKERS) as pool:
        for k, res in enumerate(pool.imap_unordered(fn, tasks), 1):
            out.append(res)
            log("%d/%d done %s %.1fs" % (k, len(tasks),
                                         {a: res[a] for a in res if a not in ("records", "seconds")},
                                         res["seconds"]), logname)
    return out


def med_table(records, N, kind, field):
    """Median across facts (already in record), then median across networks."""
    sizes = sizes_for(N)
    row = []
    for n in sizes:
        vals = [r[field] for r in records if r["N"] == N and r["n"] == n
                and r["cluster"] == kind and r[field] is not None]
        row.append(float(np.median(vals)) if vals else float("nan"))
    return row


# ---------------------------------------------------------------- section 6

def reference_check(workers=WORKERS):
    global WORKERS
    WORKERS = workers
    tasks = [(0.5, N, s) for N in (512, 1024) for s in SEEDS]
    t0 = time.time()
    res = run_pool(run_network, tasks, "reference.log")
    recs = [r for x in res for r in x["records"]]
    cells, lines = [], []
    for N in (512, 1024):
        ref = REFERENCE[N]
        lines.append("N = %d, sizes %s" % (N, ref["sizes"]))
        for kind in ("smart", "random"):
            for field, key in (("median_leak", "leak"), ("median_damage", "damage")):
                got = med_table(recs, N, kind, field)
                want = ref[(kind, key)]
                for g, w in zip(got, want):
                    okc = abs(g - w) <= 0.05 if key == "leak" else (w / 1.6 <= g <= w * 1.6)
                    cells.append(bool(okc))
                lines.append("  %-6s %-6s got  %s" % (kind, key, " ".join("%.4f" % g for g in got)))
                lines.append("  %-6s %-6s want %s" % (kind, key, " ".join("%.4f" % w for w in want)))
        sr = [r["success_rate"] for r in recs if r["N"] == N]
        lines.append("  mean success rate %.3f" % np.mean(sr))
    frac = float(np.mean(cells))
    summary = dict(fraction_within=frac, n_cells=len(cells), passed=frac >= 0.9,
                   commit=git_commit(), seconds=time.time() - t0)
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "reference_table.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n" + json.dumps(summary) + "\n")
    with open(os.path.join(LOG_DIR, "reference_records.jsonl"), "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    return summary


# ---------------------------------------------------------------- section 7 analysis

def crossing(sizes, vals, level, direction):
    """First crossing of `level`, interpolated in log(size) vs log(value).

    direction 'down': value falls to level (floor). 'up': value rises to level (ceiling).
    Returns a float size, or 'below range' / 'above range'.
    """
    if not sizes:
        return "above range"
    above = (lambda v: v >= level) if direction == "down" else (lambda v: v < level)
    if not above(vals[0]):
        return "below range"
    for k in range(len(sizes) - 1):
        if above(vals[k]) and not above(vals[k + 1]):
            x0, x1 = np.log(sizes[k]), np.log(sizes[k + 1])
            y0, y1 = np.log(max(vals[k], 1e-12)), np.log(max(vals[k + 1], 1e-12))
            if y1 == y0:
                return float(sizes[k + 1])
            return float(np.exp(x0 + (np.log(level) - y0) * (x1 - x0) / (y1 - y0)))
    return "above range"


def limits_per_network(records):
    """{(N, kind, limit): {p: {seed: size or str}}}"""
    out = {}
    for N in (1024, 512):
        for kind in ("smart", "random"):
            for p in P_VALUES:
                for seed in SEEDS:
                    rs = sorted((r for r in records if r["N"] == N and r["cluster"] == kind
                                 and r["p"] == p and r["seed"] == seed), key=lambda r: r["n"])
                    rs = [r for r in rs if r["success_rate"] >= MIN_SUCCESS]
                    sizes = [r["n"] for r in rs]
                    fl = crossing(sizes, [r["median_leak"] for r in rs], FLOOR_LEAK, "down")
                    ce = crossing(sizes, [r["median_damage"] for r in rs], CEIL_DAMAGE, "up")
                    out.setdefault((N, kind, "floor"), {}).setdefault(p, {})[seed] = fl
                    out.setdefault((N, kind, "ceiling"), {}).setdefault(p, {})[seed] = ce
    return out


def tracking_slope(lims, N, limit, n_boot=10000, seed=0):
    """Section 7.4 with the section 10 rule (drop a p if more than 2 networks have no crossing)."""
    used, dropped = {}, {}
    for p in P_VALUES:
        vals = lims[p]
        good = [v for v in vals.values() if isinstance(v, float)]
        bad = [v for v in vals.values() if not isinstance(v, float)]
        if len(bad) > 2:
            dropped[p] = {"below range": bad.count("below range"),
                          "above range": bad.count("above range")}
        else:
            used[p] = np.log(np.array(good))
    res = dict(p_used=list(used), p_dropped=dropped, slope=None, ci=None)
    if len(used) < 2:
        return res

    def fit(groups):
        xs = np.concatenate([np.full(len(g), np.log(PREDICTED[(N, limit)][p]))
                             for p, g in groups.items()])
        ys = np.concatenate(list(groups.values()))
        return float(np.polyfit(xs, ys, 1)[0])

    res["slope"] = fit(used)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        boots[b] = fit({p: g[rng.integers(len(g), size=len(g))] for p, g in used.items()})
    res["ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return res


def verdict_for(s):
    if s["slope"] is None or len(s["p_used"]) < 4:
        return "UNCLEAR"
    lo, hi = s["ci"]
    if lo >= 0.5 and hi <= 1.5:
        return "TRACKS"
    if hi < 0.5:
        return "DOES NOT TRACK"
    return "UNCLEAR"


def analyse():
    with open(os.path.join(HERE, "results.jsonl"), encoding="utf-8") as fh:
        recs = [json.loads(l) for l in fh if l.strip()]
    lims = limits_per_network(recs)
    slopes = {}
    for key in lims:
        N, kind, limit = key
        slopes["%d/%s/%s" % key] = tracking_slope(lims[key], N, limit)
    v_floor = verdict_for(slopes["1024/smart/floor"])
    v_ceil = verdict_for(slopes["1024/smart/ceiling"])
    s512 = [slopes["512/smart/floor"]["slope"], slopes["512/smart/ceiling"]["slope"]]
    if v_floor == "TRACKS" and v_ceil == "TRACKS" and all(s is not None and s > 0.5 for s in s512):
        overall = "SUPPORTED"
    elif "DOES NOT TRACK" in (v_floor, v_ceil):
        overall = "REJECTED IN THIS TEST NETWORK"
    else:
        overall = "UNCLEAR"

    order = []
    op = os.path.join(HERE, "logs", "order_records.jsonl")
    if os.path.exists(op):
        with open(op, encoding="utf-8") as fh:
            orecs = [json.loads(l) for l in fh if l.strip()]
        for p in (0.5, 0.8):
            for n in (16, 64):
                for pair in ("near", "far"):
                    row = dict(p=p, n=n, pair=pair)
                    for kind in ("smart", "random"):
                        per_net, nfail = [], 0
                        for seed in SEEDS:
                            v = [r["order_diff"] for r in orecs if r["p"] == p and r["n"] == n
                                 and r["pair"] == pair and r["cluster"] == kind
                                 and r["seed"] == seed and r["success"]]
                            nfail += sum(1 for r in orecs if r["p"] == p and r["n"] == n
                                         and r["pair"] == pair and r["cluster"] == kind
                                         and r["seed"] == seed and not r["success"])
                            if v:
                                per_net.append(np.median(v))
                        row[kind] = float(np.median(per_net)) if per_net else None
                        row[kind + "_failed_pairs"] = nfail
                    order.append(row)

    summary = dict(verdict=overall, floor=v_floor, ceiling=v_ceil, slopes=slopes,
                   limits={"%d/%s/%s" % k: {str(p): v for p, v in d.items()}
                           for k, d in lims.items()},
                   order=order)
    with open(os.path.join(HERE, "logs", "analysis.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    make_figure(lims)
    return summary


def make_figure(lims):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
    for i, N in enumerate((1024, 512)):
        for j, limit in enumerate(("floor", "ceiling")):
            ax = axes[i, j]
            ax.plot(P_VALUES, [PREDICTED[(N, limit)][p] for p in P_VALUES], "k--",
                    label="predicted")
            for kind, col, off in (("smart", "tab:blue", -0.008), ("random", "tab:orange", 0.008)):
                d = lims[(N, kind, limit)]
                for p in P_VALUES:
                    v = [x for x in d[p].values() if isinstance(x, float)]
                    ax.scatter([p + off] * len(v), v, s=8, color=col, alpha=0.35)
                # Median only where at most 2 of 10 networks have no crossing (section 10 rule).
                med = []
                for p in P_VALUES:
                    v = [x for x in d[p].values() if isinstance(x, float)]
                    med.append(np.median(v) if len(d[p]) - len(v) <= 2 else np.nan)
                lab = "%s (median)" % kind
                if np.all(np.isnan(med)):
                    lab = "%s: no crossing in most networks" % kind
                ax.plot(P_VALUES, med, "-o", color=col, label=lab)
            ax.set_yscale("log", base=2)
            ax.set_title("N = %d, %s" % (N, limit))
            ax.set_ylabel("cluster size")
            if i == 1:
                ax.set_xlabel("p")
            ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", "limits.png"), dpi=120)


# ---------------------------------------------------------------- entry

def main_run():
    t0 = time.time()
    commit = git_commit()
    tasks = [(p, N, s) for N in (1024, 512) for p in P_VALUES for s in SEEDS]
    tasks.sort(key=lambda t: -t[1])  # big networks first
    res = run_pool(run_network, tasks, "run.log")
    with open(os.path.join(HERE, "results.jsonl"), "w", encoding="utf-8") as fh:
        for x in sorted(res, key=lambda x: (x["N"], x["p"], x["seed"])):
            for r in x["records"]:
                r = dict(r, git_commit=commit)
                fh.write(json.dumps(r) + "\n")
    t1 = time.time()
    otasks = [(p, n, s) for p in (0.5, 0.8) for n in (16, 64) for s in SEEDS]
    ores = run_pool(run_order, otasks, "order.log")
    with open(os.path.join(LOG_DIR, "order_records.jsonl"), "w", encoding="utf-8") as fh:
        for x in ores:
            for r in x["records"]:
                fh.write(json.dumps(dict(r, git_commit=commit)) + "\n")
    t2 = time.time()
    info = dict(commit=commit, main_seconds=t1 - t0, order_seconds=t2 - t1)
    with open(os.path.join(LOG_DIR, "timing.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh)
    return info


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "reference":
        s = reference_check()
        print("reference: %.0f%% of %d cells within limits -> %s (%.0fs)"
              % (100 * s["fraction_within"], s["n_cells"], "PASS" if s["passed"] else "FAIL",
                 s["seconds"]))
    elif cmd == "main":
        info = main_run()
        print("main run done: %.0fs main, %.0fs order" % (info["main_seconds"],
                                                          info["order_seconds"]))
    elif cmd == "analyse":
        s = analyse()
        print("verdict:", s["verdict"], "| floor:", s["floor"], "| ceiling:", s["ceiling"])
    else:
        print(__doc__)
