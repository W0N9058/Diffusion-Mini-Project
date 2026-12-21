"""Gate boundaries and independent translation, scale and shape checks."""

import numpy as np
from metrics import classify, pose_errors


def test():
    at = dict(cross=5.0, flip=5.0, jitter=5.0)
    assert classify(False, 1, at) == ("stable", [])
    for key in at:
        assert classify(False, 1, {**at, key: 5.0000000001}) == ("unstable", [key])
    assert classify(False, 1, {k: 6 for k in at}) == (
        "unstable",
        ["cross", "flip", "jitter"],
    )
    assert classify(True, 0, {})[0] == "blocked"
    assert classify(False, 0, {})[0] == "missing"
    assert classify(False, 2, at)[0] == "multiple"
    x = np.arange(34, dtype=float).reshape(17, 2)
    box = [0, 0, 100, 100]
    m = pose_errors(x, x, box)
    assert (
        m["nme"] == m["shape"] == m["scale"] == m["position"] == 0 and m["pck"] == 100
    )
    m = pose_errors(x, x + [3, 4], box)
    np.testing.assert_allclose(
        [m["pck"], m["position"], m["nme"], m["scale"], m["shape"]],
        [100, 5, 5, 0, 0],
        atol=1e-9,
    )
    m = pose_errors(x, x + [300, 400], box)
    assert m["nme"] == 500 and m["pck"] == 0
    assert classify(False, 1, at)[0] == "stable"
    m = pose_errors(x, 2 * x - x.mean(0), box)
    np.testing.assert_allclose(
        [m["scale"], m["shape"], m["position"]], [100, 0, 0], atol=1e-9
    )
    m = pose_errors(x, x[::-1], box)
    assert m["shape"] > 0 and m["scale"] == m["position"] == 0
    print("PASS: thresholds, exclusions, NME/PCK, translation, scale and orientation")


if __name__ == "__main__":
    test()
