"""HRNet-W32 loading, crop and differentiable joint estimator."""

import hashlib
import importlib.util

import numpy as np
import torch
from PIL import Image

ARCH_URL = "https://raw.githubusercontent.com/HRNet/HRNet-Human-Pose-Estimation/master/lib/models/pose_hrnet.py"
CKPT_URL = (
    "https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/coco/"
    "td-hm_hrnet-w32_8xb64-210e_coco-256x192-81c58e40_20220909.pth"
)
BETA = 50.0


class Config(dict):
    __getattr__ = dict.__getitem__


class TrainingHistory:
    """Placeholder for unused checkpoint metadata from MMEngine."""


def load_model(source, checkpoint):
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "7fe2b84f22ce68b9dd02b41820cd748ef5a5127ff21d3323d7575abf8c768fe2"
    ):
        raise ValueError(f"Unexpected architecture file. See {ARCH_URL}")
    if (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        != "81c58e403a1ba13a741eb02ba790b5b78bff2a45a9390feebf875f43b8502c8f"
    ):
        raise ValueError(f"Unexpected checkpoint. See {CKPT_URL}")
    spec = importlib.util.spec_from_file_location("pose_hrnet", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    extra = Config(FINAL_CONV_KERNEL=1, PRETRAINED_LAYERS=[])
    for stage, modules in [(2, 1), (3, 4), (4, 3)]:
        extra[f"STAGE{stage}"] = Config(
            NUM_MODULES=modules,
            NUM_BRANCHES=stage,
            BLOCK="BASIC",
            NUM_BLOCKS=[4] * stage,
            NUM_CHANNELS=[32, 64, 128, 256][:stage],
            FUSE_METHOD="SUM",
        )
    model = module.PoseHighResolutionNet(
        Config(MODEL=Config(NUM_JOINTS=17, EXTRA=extra))
    )
    metadata_types = [
        np.ndarray,
        np.dtype,
        (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        (np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        (TrainingHistory, "mmengine.logging.history_buffer.HistoryBuffer"),
        *(type(np.dtype(t)) for t in ("uint8", "int32", "int64", "float32", "float64")),
    ]
    with torch.serialization.safe_globals(metadata_types):
        raw = torch.load(checkpoint, map_location="cpu", weights_only=True)[
            "state_dict"
        ]
    for key, expected in [
        ("mean", [123.675, 116.28, 103.53]),
        ("std", [58.395, 57.12, 57.375]),
    ]:
        np.testing.assert_allclose(
            raw.pop("data_preprocessor." + key).flatten().numpy(), expected, rtol=1e-5
        )
    state = {
        k.removeprefix("backbone.").removeprefix("head."): v for k, v in raw.items()
    }
    model.load_state_dict(state, strict=True)
    return model.eval()


def crop_person(image, bbox):
    x, y, w, h = bbox
    crop_width = max(w, h * 192 / 256) * 1.25
    step = crop_width / 192
    left, top = x + w / 2 - 96 * step, y + h / 2 - 128 * step
    # Pillow uses pixel-edge coordinates. Match the center-based affine used in pose estimation.
    offset = (1 - step) / 2
    params = (step, 0, left + offset, 0, step, top + offset)
    crop = image.transform(
        (192, 256), Image.Transform.AFFINE, params, Image.Resampling.BILINEAR
    )
    return np.asarray(crop), (left, top, step)


def soft_coordinates(heatmaps):
    batch, joints, height, width = heatmaps.shape
    probs = (
        (BETA * heatmaps.float())
        .reshape(batch, joints, -1)
        .softmax(-1)
        .reshape_as(heatmaps)
    )
    x = (probs.sum(2) * torch.arange(width, device=probs.device)).sum(-1)
    y = (probs.sum(3) * torch.arange(height, device=probs.device)).sum(-1)
    return torch.stack((x, y), dim=-1)
