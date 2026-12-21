"""All parameters in percent, distances use Euclidean image pixels. Gating is GT-independent."""

import numpy as np

STATES = ["stable", "unstable", "multiple", "missing", "blocked"]
CHECKS = ["cross", "flip", "jitter"]
METRICS = ["nme", "pck", "position", "scale", "shape"]


def classify(blocked, count, tests):
    if blocked:
        return "blocked", ["safety_filter"]
    if count == 0:
        return "missing", ["no_person_at_0.8"]
    if count > 1:
        return "multiple", ["multiple_people_at_0.8"]
    assert all(np.isfinite(tests[k]) and tests[k] >= 0 for k in CHECKS)
    failed = [k for k in CHECKS if tests[k] > 5.0]
    return ("unstable", failed) if failed else ("stable", [])


def pose_errors(target, estimate, box):
    t, p = map(lambda x: np.array(x, float), (target, estimate))
    assert t.shape == p.shape == (17, 2)

    def rms(x):
        return np.sqrt(np.mean(np.sum(x * x, axis=1)))

    size = np.sqrt(box[2] * box[3])
    jt = np.linalg.norm(p - t, axis=1) / size * 100
    tc = t.mean(0)
    pc = p.mean(0)
    rt = rms(t - tc)
    rp = rms(p - pc)
    assert min(size, rt, rp) > 0
    aligned = (p - pc) * (rt / rp) + tc
    shape = np.linalg.norm(aligned - t, axis=1).mean() / size * 100
    return dict(
        nme=float(jt.mean()),
        pck=float(100 * np.mean(jt <= 5)),
        position=float(100 * np.linalg.norm(pc - tc) / size),
        scale=float(100 * abs(rp / rt - 1)),
        shape=float(shape),
        joint_errors=jt.tolist(),
    )
