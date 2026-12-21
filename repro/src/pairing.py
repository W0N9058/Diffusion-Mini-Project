"""Paired and common-stability bootstrap for training poses and reward ablations."""

import itertools
import statistics as st

import numpy as np

PIDS = ["T02", "T03"]
LAM = [5, 25, 50]
STEPS = [50, 100]
MET = ["pixel", "nme", "pck", "position", "scale", "shape"]
SEEDS = list(range(20))


def key(l, k):
    return f"{l}_{k}" if k else "base"


def quant(v):
    return np.quantile(v, [0.025, 0.975]).tolist()


def comp(a, b, seeds, rseed):
    n = len(seeds)
    z = dict(n=n, seeds=seeds, metrics={})
    if not n:
        return z
    ix = np.random.default_rng(rseed).integers(0, n, (10000, n))
    for m in MET:
        x, y = np.array([(a[i][m], b[i][m]) for i in seeds]).T
        g = y - x if m == "pck" else x - y
        z["metrics"][m] = dict(
            before=float(x.mean()),
            after=float(y.mean()),
            gain=float(g.mean()),
            median_gain=float(np.median(g)),
            improved=int(sum(g > 0)),
            worse=int(sum(g < 0)),
            ci95=quant(g[ix].mean(1)) if n > 1 else None,
        )
        if m == "pixel" and n > 1:
            leave = (g.sum() - g) / (n - 1)
            worst = int(np.argmax(np.abs(leave - g.mean())))
            z["metrics"][m].update(
                loo_range=[float(leave.min()), float(leave.max())],
                influential_seed=seeds[worst],
                influential_gain=float(g[worst]),
                loo_at_seed=float(leave[worst]),
            )
    return z


def both(d, keys):
    return [s for s in SEEDS if all(d[k][s]["status"] == "stable" for k in keys)]


def pairs(d, x, y, seed):
    a, b = d[x], d[y]
    q = comp(a, b, both(d, [x, y]), seed)
    A = set(both(d, [x]))
    B = set(both(d, [y]))
    change = np.array([int(i in B) - int(i in A) for i in SEEDS]) * 100
    ix = np.random.default_rng(seed).integers(0, 20, (10000, 20))
    q["stability"] = dict(
        before=len(A),
        after=len(B),
        gained=sorted(B - A),
        lost=sorted(A - B),
        neither=sorted(set(SEEDS) - A - B),
        pp=float(change.mean()),
        ci95=quant(change[ix].mean(1)),
    )
    return q


def common(d, keys, seed):
    seeds = both(d, keys)
    q = dict(seeds=seeds, n=len(seeds), means={}, contrasts={})
    if not seeds:
        return q
    for k in keys:
        q["means"][k] = {m: st.mean(d[k][s][m] for s in seeds) for m in MET}
    for x, y in itertools.combinations(keys, 2):
        q["contrasts"][x + "_" + y] = comp(d[x], d[y], seeds, seed)["metrics"]
    return q
