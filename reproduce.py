"""Recompute the paper's statistics from individual observations, without inference."""

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "repro/records"
INPUT = ROOT / "repro/inputs"
sys.path.insert(0, str(ROOT / "repro/src"))
TS = [f"T{i:02d}" for i in range(1, 6)]
ES = [f"E{i:03d}" for i in range(1, 101)]
STEPS = (50, 100, 200, 500)
SEEDS = range(20)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(test, msg):
    if not test:
        raise ValueError(msg)


def records(name, fresh):
    if not fresh:
        with gzip.open(DATA / f"{name}.jsonl.gz", "rt") as fp:
            yield from map(json.loads, fp)
        return
    if name == "training":
        for f in sorted((ROOT / "runs/training").glob("T*_L*/attempts/*.json")):
            t, l = f.parents[1].name.split("_L")
            yield dict(model=t, lam=int(l), **read(f))
    else:
        for f in sorted((ROOT / "runs/samples").glob("*/*/*.json")):
            row = read(f)
            check(sha(f.with_suffix(".png")) == row["sha256"], str(f))
            yield row


def inputs():
    plan = read(INPUT / "plan.json")
    check(
        sha(INPUT / "selection.json") == plan["selection_file_sha256"],
        "Selection checksum mismatch",
    )
    targets = {p["id"]: p for p in read(INPUT / "selection.json")["poses"]}
    check(list(targets) == TS + ES, "Pose IDs")
    check(
        not {targets[t]["image_id"] for t in TS} & {targets[e]["image_id"] for e in ES},
        "Source photo leakage",
    )
    for p in targets.values():
        check(sha(INPUT / p["control_file"]) == p["control_sha256"], p["id"])
        check(
            len(p["coco17_512"]) == 17
            and math.isclose(
                p["person_size_px"], math.sqrt(math.prod(p["bbox_512"][2:]))
            ),
            p["id"],
        )
    return targets


def measurements(targets, fresh, full):
    if full:
        from metrics import classify, pose_errors
    rows = {}
    for r in records("measurements", fresh):
        m, p, k, l, s = (r[x] for x in ["model", "pose", "step", "lam", "seed"])
        key = (m, p, k, l, s)
        check(key not in rows and p in targets and s in SEEDS, key)
        count = r["person_count"]
        failed = (
            []
            if count != 1
            else [x for x in ("cross", "flip", "jitter") if not 0 <= r[x] <= 5]
        )
        state = (
            "blocked"
            if r["blocked"]
            else "missing"
            if count == 0
            else "multiple"
            if count > 1
            else "unstable"
            if failed
            else "stable"
        )
        check(state == r["status"], key)
        if full:
            st, why = classify(r["blocked"], count, r)
            check(st == state, key)
            r["reasons"] = why
        if state == "stable":
            t = targets[p]
            distances = [
                math.dist(a, b)
                for a, b in zip(t["coco17_512"], r["hrnet"], strict=True)
            ]
            r["pixel"] = fmean(distances)
            check(math.isfinite(r["pixel"]), key)
            r["pck"] = (
                100 * sum(d <= t["person_size_px"] * 0.05 for d in distances) / 17
            )
            if full:
                r.update(pose_errors(t["coco17_512"], r["hrnet"], t["bbox_512"]))
                r["pixel"] = r["nme"] * t["person_size_px"] / 100
        rows[key] = r
    check(len(rows) == 12660, f"Expected 12660 unique measurements, got {len(rows)}")
    return rows


def training(fresh):
    groups = defaultdict(list)
    for r in records("training", fresh):
        groups[r["model"], r["lam"]].append(r)
    out = {}
    for t in TS:
        order = None
        for l in [5, 25, 50] if t in ("T02", "T03") else [5]:
            logs = groups[t, l]
            seeds = [x["seed"] for x in logs]
            if order is None:
                order = seeds
            check(
                len(set(seeds)) == len(seeds)
                and min(seeds) > 19
                and seeds == order[: len(seeds)],
                (t, l, "seed order"),
            )
            ok = [x for x in logs if x["status"] == "stable"]
            check(
                [x["step"] for x in ok] == list(range(1, 501 if l == 5 else 101)),
                (t, l, "updates"),
            )
            for x in ok:
                check(
                    math.isclose(x["reward"], -l * x["pixel"] / 512, rel_tol=1e-5)
                    and x["param_grad"] > 0
                    and x["terminal_norm"] > 0,
                    (t, l, x["step"]),
                )
            out[f"{t}_L{l}"] = dict(
                attempts=len(logs),
                updates=len(ok),
                stable_fraction=len(ok) / len(logs),
                relative_change=ok[-1]["relative_delta"],
                windows=[
                    dict(
                        step=i,
                        **{
                            key: fmean(x[key] for x in ok[i - 50 : i])
                            for key in (
                                "reward",
                                "pixel",
                                "loss",
                                "terminal_norm",
                                "param_grad",
                                "relative_delta",
                            )
                        },
                        clipped_fraction=fmean(
                            x["param_grad"] > 1 for x in ok[i - 50 : i]
                        ),
                    )
                    for i in range(50, len(ok) + 1, 50)
                ],
            )
    return out


def compare_tree(actual, expected, key="transfer"):
    """Compare every stored scientific result with a numerical tolerance."""
    if isinstance(expected, dict):
        check(actual.keys() == expected.keys(), key)
        for k, v in expected.items():
            compare_tree(actual[k], v, key + "." + k)
    elif isinstance(expected, list):
        for j, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare_tree(a, b, f"{key}[{j}]")
    elif isinstance(expected, float):
        check(math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-8), key)
    else:
        check(actual == expected, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run 10,000-draw bootstrap, correlations and bias analysis (NumPy, SciPy)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Use a complete new GPU run instead of recorded measurements",
    )
    args = parser.parse_args()
    output = ROOT / "runs" / ("new-analysis" if args.fresh else "analysis")
    output.mkdir(parents=True, exist_ok=True)
    targets = inputs()
    rows = measurements(targets, args.fresh, args.full)
    train = training(args.fresh)

    def sample(m, p, k=0, l=0):
        return [rows[m, p, k, l, s] for s in SEEDS]

    def pair(a, b):
        return [
            (x["pixel"], y["pixel"])
            for x, y in zip(a, b, strict=True)
            if x["status"] == y["status"] == "stable"
        ]

    def gain(pairs):
        return fmean(u - v for u, v in pairs) if pairs else None

    base = {p: sample("base", p) for p in targets}
    rates = Counter(x["status"] for group in base.values() for x in group)
    print("Exp 1 | Baseline:", dict(rates))
    print(
        "Exp 2 | Accepted updates:",
        sum(x["updates"] for x in train.values()),
        "(including ablation)",
    )
    changes = {}
    unseen = {}
    ablation = {}
    pool = []
    print("Model   Train pairs   Gain (px)   Unseen poses   Pairs    Gain (px)")
    for t in TS:
        changes[t] = {}
        for k in STEPS:
            paired = pair(base[t], sample(t, t, k, 5))
            changes[t][k] = dict(pairs=len(paired), gain=gain(paired))
            if k == 500:
                pool += paired
        eval_pairs = [pair(base[e], sample(t, e, 500, 5)) for e in ES]
        valid = [gain(z) for z in eval_pairs if z]
        unseen[t] = dict(
            poses=len(valid),
            pairs=sum(map(len, eval_pairs)),
            gain=fmean(valid) if valid else None,
        )

        def fmt(x):
            return f"{x:+.3f}" if x is not None else "NA"

        print(
            f"{t} {len(paired):>10} {fmt(gain(paired)):>13} {len(valid):>13} {unseen[t]['pairs']:>9} {fmt(unseen[t]['gain']):>12}"
        )
    for t in ["T02", "T03"]:
        ablation[t] = {}
        for k in [50, 100]:
            groups = [base[t]] + [sample(t, t, k, l) for l in (5, 25, 50)]
            seeds = [
                s for s in SEEDS if all(g[s]["status"] == "stable" for g in groups)
            ]
            ablation[t][k] = dict(
                seeds=seeds,
                gains={
                    l: gain([(base[t][s]["pixel"], g[s]["pixel"]) for s in seeds])
                    for l, g in zip([5, 25, 50], groups[1:])
                },
            )
    total = sum(x["pairs"] for x in unseen.values())
    mean = fmean(x["gain"] for x in unseen.values() if x["gain"] is not None)
    before, after = (fmean(x) for x in zip(*pool))
    print(f"Exp 3 | {len(pool)} pairs: {before:.3f} -> {after:.3f} px")
    print("Exp 3-1 | 100-step common-seed gains (lambda 5, 25, 50):")
    for t in ablation:
        print(t, *(fmt(v) for v in ablation[t][100]["gains"].values()))
    print(
        f"Exp 4 | {total} matched pairs, equal-pose then equal-model gain {mean:+.6f} px"
    )
    summary = dict(
        baseline=rates,
        training=train,
        self_pose=changes,
        ablation=ablation,
        transfer=unseen,
        model_mean=mean,
    )
    if not args.fresh:
        ref = read(DATA / "reference.json")
        check(
            rates["stable"] == 1366 and len(pool) == 71 and total == 5801,
            "Sample count mismatch",
        )
        for t in TS:
            for k in STEPS:
                b = ref["training"][t][str(k)]
                check(
                    b["both"] == changes[t][k]["pairs"]
                    and math.isclose(
                        changes[t][k]["gain"],
                        b["metrics"]["pixel"]["gain"],
                        abs_tol=1e-9,
                    ),
                    (t, k),
                )
            b = ref["transfer"]["models"][t]["main"]
            check(
                (b["pairs"], b["n"]) == (unseen[t]["pairs"], unseen[t]["poses"])
                and math.isclose(
                    b["pose"]["pixel"]["gain"]["mean"], unseen[t]["gain"], abs_tol=1e-9
                ),
                t,
            )
    save(output / "summary.json", summary)
    if args.full:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        import pairing
        import transfer

        details = {}
        for j, t in enumerate(TS):
            for k in STEPS:
                lambdas = [5, 25, 50] if t in ("T02", "T03") and k <= 100 else [5]
                d = {"base": base[t], **{str(l): sample(t, t, k, l) for l in lambdas}}
                seed = 20261220 + 1000 * j + k
                q = {str(l): pairing.pairs(d, "base", str(l), seed) for l in lambdas}
                q["common"] = pairing.common(d, list(d), seed)
                details[f"{t}_{k}"] = q
                if not args.fresh:
                    for a, b in zip(
                        q["5"]["metrics"]["pixel"]["ci95"],
                        ref["training"][t][str(k)]["metrics"]["pixel"]["ci95"],
                        strict=True,
                    ):
                        check(abs(a - b) < 1e-8, (t, k, "CI"))
        save(output / "paired_training.json", details)
        v = transfer.analyze(output, TS, ES, rows, targets)
        if not args.fresh:
            compare_tree(v, ref["transfer"])
        print("Exp 4 | Paired 95% interval:", v["model_average"]["pixel"]["ci"])
        if not args.fresh:
            for a, b in zip(
                v["model_average"]["pixel"]["ci"],
                ref["transfer"]["model_average"]["pixel"]["ci"],
                strict=True,
            ):
                check(abs(a - b) < 1e-8, "Exp 4 CI")
    print("PASS |", output.relative_to(ROOT))


if __name__ == "__main__":
    main()
