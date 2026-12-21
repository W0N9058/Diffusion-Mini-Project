"""Exp 4. Shared evaluation-pose resampling. All pair masks precede averaging."""

import json
from collections import Counter
from itertools import combinations

import numpy as np
from metrics import STATES
from scipy.stats import spearmanr

MET = ["pixel", "nme", "pck", "position", "scale", "shape"]
AX = ["shape", "position", "scale"]
SEEDS = range(20)


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False) + "\n")


BS = 10000
MASTER = 20261221
sign = np.array([1.0, 1.0, -1.0, 1.0, 1.0, 1.0])
CATS = [
    "positive_transfer",
    "shared_improvement",
    "possible_bias",
    "general_degradation",
    "tie",
]


def desc(p):
    p = np.asarray(p, dtype=float)
    mu = p.mean(axis=-2)
    c = p - mu[..., None, :]
    r = np.sqrt((c * c).sum(-1).mean(-1))
    assert not np.any(r <= 0)
    return (c / r[..., None, None], mu, r)


def distances(a, b):
    x, m, r = a
    y, n, s = b
    return np.stack(
        (
            np.linalg.norm(x - y, axis=-1).mean(-1),
            np.linalg.norm(m - n, axis=-1),
            np.abs(np.log(r / s)),
        ),
        axis=-1,
    )


def d_to(a, b):
    return distances(desc(a), desc(b))


def safe_div(x, d):
    return np.divide(
        x, d, out=np.full(np.broadcast_shapes(x.shape, d.shape), np.nan), where=d != 0
    )


def avg(x, axis):
    return safe_div(np.nansum(x, axis=axis), np.isfinite(x).sum(axis=axis))


def summary(v, draws):
    draws = draws[np.isfinite(draws)]
    return (
        dict(
            mean=float(v),
            ci=np.quantile(draws, [0.025, 0.975]).tolist(),
            draws=len(draws),
        )
        if len(draws)
        else dict(mean=None, ci=None, draws=0)
    )


def boot(x, weights=None):
    x = np.asarray(x, float)
    assert x.shape == (N,)
    w = np.ones(N) if weights is None else np.asarray(weights, float)
    w = np.where(np.isfinite(x), w, 0)
    a = np.nan_to_num(x) * w
    sim = safe_div(W @ a, W @ w)
    return summary(a.sum() / w.sum() if w.sum() else np.nan, sim), sim


def stat(x, w=None):
    return boot(x, w)[0]


def signed(a, b):
    # Enumerated in the order specified by the research questions. Zero is separate.
    return np.select(
        [(a > 0) & (b < 0), (a > 0) & (b > 0), (a < 0) & (b > 0), (a < 0) & (b < 0)],
        range(4),
        4,
    )


def correlations(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.ptp(x[mask]) == 0 or np.ptp(y[mask]) == 0:
        return dict(mean=None, ci=None, draws=0, n=int(mask.sum()))
    actual = spearmanr(x[mask], y[mask]).statistic
    # Rank each resample with mean ranks at ties, using multiplicities of each pose.
    w = W[:, mask]

    def ranks(v):
        levels, group = np.unique(v[mask], return_inverse=True)
        if len(levels) == mask.sum():
            counts = w[:, np.argsort(group)]
        else:
            counts = w @ (group[:, None] == np.arange(len(levels))).astype(float)
        mid = counts.cumsum(1) - counts * 0.5
        return mid[:, group] - w.sum(1)[:, None] * 0.5

    rx = ranks(x)
    ry = ranks(y)
    draws = safe_div(
        (w * rx * ry).sum(1), np.sqrt((w * rx**2).sum(1) * (w * ry**2).sum(1))
    )
    return dict(**summary(actual, draws), n=int(mask.sum()))


def clean(x):
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.bool_, np.integer)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    return x


def counts(c):
    return {s: int((c == i).sum()) for i, s in enumerate(STATES)}


def scores(x, y, ok, min_n):
    n = ok.sum(1)
    take = n >= min_n
    before = avg(np.where(ok[:, :, None], x, np.nan), 1)
    after = avg(np.where(ok[:, :, None], y, np.nan), 1)
    before[~take] = np.nan
    after[~take] = np.nan
    delta = (before - after) * sign

    def table(w):
        return {
            m: {
                "before": stat(before[:, j], w),
                "after": stat(after[:, j], w),
                "gain": stat(delta[:, j], w),
            }
            for j, m in enumerate(MET)
        }

    q = dict(
        n=int(take.sum()),
        pairs=int(n[take].sum()),
        pose=table(None),
        sample=table(n),
        improved=int((delta[:, 0] > 0).sum()),
        worse=int((delta[:, 0] < 0).sum()),
        same=int((delta[:, 0] == 0).sum()),
    )
    return q, before, after, delta


def bias_group(i, bias, target, coefs, ok, min_n, TS):
    n = ok.sum(1)
    take = n >= min_n
    valid = ok & take[:, None]
    results = {}
    for j, axis in enumerate(AX):
        own = bias[:, :, i, j]
        other = np.delete(bias[:, :, :, j], i, 2).mean(2)

        def box(vals):
            return stat(avg(np.where(valid, vals, np.nan), 1))

        def quadrant(a):
            q = signed(a, own)
            return {
                label: dict(
                    pairs=int(np.sum((q == idx) & valid)),
                    percent=box(100.0 * (q == idx)),
                )
                for idx, label in enumerate(CATS)
            }

        results[axis] = dict(
            own=box(own),
            others=box(other),
            specific=box(own - other),
            target_gain=box(target[:, :, j]),
            distances={t: box(bias[:, :, h, j]) for h, t in enumerate(TS)},
            cases=quadrant(target[:, :, j]),
            cases_exp1_percent_errors=quadrant(coefs[:, :, MET.index(axis)]),
            closer_percent=box(100.0 * (own > 0)),
        )
    return results


def analyze(dest, models, poses, records, P):
    TS = models
    global N, W
    N = len(poses)
    draws = np.random.default_rng(MASTER).integers(0, N, (BS, N))
    W = np.array([np.bincount(row, minlength=N) for row in draws], float)
    allids = ["base"] + models
    shape = (len(allids), N, 20)
    vals = np.full(shape + (len(MET),), np.nan)
    est = np.full(shape + (17, 2), np.nan)
    code = np.zeros(shape, int)
    fail = {}
    exclusions = {}
    rates = {}
    for m, t in enumerate(allids):
        reasons = Counter()
        for h, e in enumerate(poses):
            for s in SEEDS:
                r = records["base", e, 0, 0, s] if not m else records[t, e, 500, 5, s]
                code[m, h, s] = STATES.index(r["status"])
                reasons.update(r["reasons"])
                if not code[m, h, s]:
                    vals[m, h, s] = [r[k] for k in MET]
                    est[m, h, s] = r["hrnet"]
        fail[t] = counts(code[m])
        exclusions[t] = dict(reasons)
        rates[t] = stat((code[m] == 0).mean(1) * 100)
    ok = code == 0
    assert np.array_equal(np.isfinite(vals[..., 0]), ok)
    ctrl = np.array([P[t]["coco17_512"] for t in TS])
    goals = np.array([P[e]["coco17_512"] for e in poses])
    distances_gt = d_to(goals[:, None], ctrl[None])
    train_dist = d_to(est[:, :, :, None], ctrl[None, None, None])
    eval_dist = d_to(est, goals[None, :, None])
    same = ok.all(0)
    samples = []
    summaries = {}
    pose_rows = {}
    joint = []
    for k, t in enumerate(models):
        idx = TS.index(t)
        m = k + 1
        matched = ok[0] & ok[m]
        n = matched.sum(1)
        a = vals[0]
        b = vals[m]
        delta = (a - b) * sign
        bias = train_dist[0] - train_dist[m]
        target = eval_dist[0] - eval_dist[m]
        own = bias[:, :, idx]
        other = np.delete(bias, idx, axis=2).mean(2)
        trans = np.stack(
            [matched, ok[0] & ~ok[m], ~ok[0] & ok[m], ~ok[0] & ~ok[m]], 2
        ).sum(1)
        r = dict(
            transitions=trans.sum(0),
            stability_gain=stat(100.0 * (ok[m].astype(float) - ok[0]).mean(1)),
            zero=[poses[i] for i in np.where(n == 0)[0]],
            low=[poses[i] for i in np.where((n > 0) & (n < 5))[0]],
        )
        for minimum, name in [(1, "main"), (5, "sensitivity")]:
            block, pre, post, g = scores(a, b, matched, minimum)
            block["correlation"] = {
                met: {
                    axis: correlations(distances_gt[:, idx, j], g[:, MET.index(met)])
                    for j, axis in enumerate(AX)
                }
                for met in ["pixel", "nme"]
            }
            block["bias"] = bias_group(idx, bias, target, delta, matched, minimum, TS)
            r[name] = block
            if minimum == 1:
                joint.append(g)
        r["shared_all_models"] = scores(a, b, same, 1)[0]
        summaries[t] = r
        pose_rows[t] = {}
        for h, e in enumerate(poses):
            mask = matched[h]
            seeds = np.nonzero(mask)[0]

            def rowmean(z):
                return z[h, mask].mean(0) if len(seeds) else None

            row = dict(
                n=int(n[h]),
                seeds=seeds,
                transition=trans[h],
                similarity=distances_gt[h, idx],
                before=rowmean(a),
                after=rowmean(b),
                gain=rowmean(delta),
                bias=rowmean(own),
                bias_controls=rowmean(bias),
                specific=rowmean(own - other),
                target=rowmean(target),
                stable_before=int(ok[0, h].sum()),
                stable_after=int(ok[m, h].sum()),
            )
            pose_rows[t][e] = row
            for s in seeds:
                samples.append(
                    [
                        t,
                        e,
                        int(s),
                        delta[h, s],
                        own[h, s],
                        target[h, s],
                        other[h, s],
                        signed(target[h, s], own[h, s]),
                        bias[h, s],
                    ]
                )
    contrast = {}
    for i, j in combinations(range(len(models)), 2):
        x, y = models[i], models[j]
        mask = ok[0] & ok[i + 1] & ok[j + 1]
        # Difference in gains, first model minus second on the same E and seed.
        g = (vals[j + 1] - vals[i + 1]) * sign
        assert np.isfinite(g[mask]).all()
        contrast[x + "-" + y] = dict(
            n=int(mask.any(1).sum()),
            pairs=int(mask.sum()),
            gain_difference={
                m: stat(avg(np.where(mask, g[:, :, h], np.nan), 1))
                for h, m in enumerate(MET)
            },
        )
    pooled = {}
    for j, metric in enumerate(MET):
        v = [boot(g[:, j]) for g in joint]
        pooled[metric] = summary(
            np.mean([x[0]["mean"] for x in v]), np.mean([x[1] for x in v], axis=0)
        )
    overall = {}
    for j, axis in enumerate(AX):
        overall[axis] = {}
        for field in ["bias", "specific", "target"]:
            v = [
                boot(
                    np.array(
                        [
                            r[field][j] if r[field] is not None else np.nan
                            for r in pose_rows[t].values()
                        ]
                    )
                )
                for t in models
            ]
            overall[axis][field] = summary(
                np.mean([x[0]["mean"] for x in v]), np.mean([x[1] for x in v], axis=0)
            )
    out = dict(
        models=summaries,
        transitions=[
            "stable_stable",
            "stable_failed",
            "failed_stable",
            "failed_failed",
        ],
        states=fail,
        reasons=exclusions,
        stability=rates,
        metrics=MET,
        axes=AX,
        categories=CATS,
        contrasts=contrast,
        model_average=pooled,
        model_average_bias=overall,
        common_pairs=int(same.sum()),
        common_poses=int(same.any(1).sum()),
        poses=poses,
        bootstrap=dict(
            seed=MASTER,
            draws=BS,
            unit="evaluation pose, shared across models",
            ci="percentile 2.5/97.5",
        ),
    )
    write(dest / "results.json", clean(out))
    write(dest / "by_pose.json", clean(pose_rows))
    write(
        dest / "paired.json",
        clean(
            dict(
                fields=[
                    "model",
                    "pose",
                    "seed",
                    "gain",
                    "own_bias",
                    "target_distance_gain",
                    "other_mean_bias",
                    "case_index",
                    "bias_to_T01_T05",
                ],
                metrics=MET,
                axes=AX,
                cases=CATS,
                rows=samples,
            )
        ),
    )
    return clean(out)
