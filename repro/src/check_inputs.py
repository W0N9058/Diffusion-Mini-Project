"""Check that all skeleton targets are reproducible from COCO coordinates."""

import hashlib
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "inputs"


def test():
    poses = json.loads((root / "selection.json").read_text())["poses"]
    assert len(poses) == 105
    for pose in poses:
        w, h = pose["width"], pose["height"]
        scale = 512 / max(w, h)
        xy = [
            (x * scale + (512 - w * scale) / 2, y * scale + (512 - h * scale) / 2)
            for x, y, v in pose["keypoints"]
            if v == 2
        ]
        assert len(xy) == 17
        assert all(
            math.dist(a, b) < 1e-8 for a, b in zip(xy, pose["coco17_512"], strict=True)
        )
        indices = [0, None, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]
        neck = [(a + b) / 2 for a, b in zip(xy[5], xy[6])]
        op = [xy[i] if i is not None else neck for i in indices]
        assert all(
            math.dist(a, b) < 1e-8
            for a, b in zip(op, pose["openpose18_512"], strict=True)
        )
        assert (
            hashlib.sha256((root / pose["control_file"]).read_bytes()).hexdigest()
            == pose["control_sha256"]
        )
    print("PASS | 105 skeletons, COCO-17 to OpenPose-18 geometry and image hashes")


if __name__ == "__main__":
    test()
