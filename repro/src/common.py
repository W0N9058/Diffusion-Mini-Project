"""Shared model loading, HRNet gate and per-experiment configuration."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torchvision
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
from evaluate_hrnet import crop_person, load_model, soft_coordinates
from metrics import classify, pose_errors
from safetensors.torch import load_file

CODE = Path(__file__).resolve().parent
EXP = CODE.parent / "inputs"
ROOT = CODE.parents[1] / "runs"
MODELS = Path(os.environ.get("POSE_MODELS", ROOT / "models")).resolve()

torch.set_num_threads(4)
torch.backends.cudnn.benchmark = False


def read(p):
    return json.loads(p.read_text())


def write(p, v):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


lam = int(os.environ.get("AM_LAMBDA", 5))
C = read(EXP / ("settings.json" if lam == 5 else "ablation.json"))
if lam != 5:
    assert lam in C["reward_scales"] and os.environ["AM_POSE"] in C["ablation_poses"]
    C["reward_scale"] = float(lam)
pid = os.environ["AM_POSE"]
j = C["poses"].index(pid)
C["pose"] = pid
C["seed_master"] += 10 * j
C["train_seed_lower"] += 400000000 * j
C["train_seed_upper"] = C["train_seed_lower"] + 400000000
S = read(EXP / "selection.json")
assert (
    S["selection_sha256"] == C["selection"] and S["poses"][2]["annotation_id"] == 440970
)
P = next(p for p in S["poses"] if p["id"] == C["pose"])
CTRL = EXP / P["control_file"]
assert sha(CTRL) == P["control_sha256"]
PLAN = read(EXP / "plan.json")
assert (
    PLAN["params"]["prompt"] == C["prompt"]
    and PLAN["params"]["guidance_scale"] == C["cfg"]
)
assert (
    PLAN["params"]["controlnet_conditioning_scale"] == C["control_scale"] == 1
    and PLAN["params"]["num_inference_steps"] == C["n_steps"] == 30
)
assert sha(EXP / "selection.json") == PLAN["selection_file_sha256"]
MON = list(
    range(C["monitor_seed_start"], C["monitor_seed_start"] + C["monitor_seed_count"])
)
assert (lam != 5 or min(MON) > 19) and max(MON) < C["train_seed_lower"]
RUN = ROOT / "training" / f"{pid}_L{lam}"
RUN.mkdir(exist_ok=True, parents=True)


def validate_weights():
    for item in read(EXP / "weights.json"):
        p = MODELS / item["path"]
        v = item["digest"]
        assert (
            sha(p)
            if len(v) == 64
            else hashlib.sha1(
                f"blob {p.stat().st_size}\0".encode() + p.read_bytes()
            ).hexdigest()
        ) == v


def pipeline():
    kw = dict(
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
    )
    cn = ControlNetModel.from_pretrained(str(MODELS / "cn"), **kw)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        str(MODELS / "sd"), controlnet=cn, **kw
    ).to("cuda")
    assert (
        pipe.safety_checker is not None
        and type(pipe.scheduler).__name__ == "PNDMScheduler"
    )
    assert pipe.scheduler.config.prediction_type == "epsilon"
    for m in [cn, pipe.unet, pipe.text_encoder, pipe.vae, pipe.safety_checker]:
        m.requires_grad_(False).eval()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def ckpt(step):
    return RUN / "checkpoints" / f"step_{step:03d}.safetensors"


def load_heads(cn, step):
    if not step:
        return
    data = load_file(str(ckpt(step)))
    expected = {
        k
        for k, _ in cn.named_parameters()
        if k.startswith(("controlnet_down_blocks.", "controlnet_mid_block."))
    }
    assert set(data) == expected and len(expected) == 26
    cn.load_state_dict(data, strict=False)


def L(a, b):
    return np.linalg.norm(a - b, axis=1)


def det_model():
    net = torchvision.models.detection.keypointrcnn_resnet50_fpn(
        weights=None, weights_backbone=None
    )
    ck = MODELS / "keypoint.pth"
    assert hashlib.sha256(ck.read_bytes()).hexdigest().startswith("fc266e95")
    net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    return net.eval().to("cuda")


def calc(hr, im, r, chosen):
    box = np.array(chosen["box"])
    x, y, w, h = box
    ds = math.sqrt(w * h)
    perturbed = [
        box,
        [x - w * 0.05, y - h * 0.05, 1.1 * w, 1.1 * h],
        [x + w * 0.05, y + h * 0.05, 0.9 * w, 0.9 * h],
    ]
    crops, af = zip(*(crop_person(im, b) for b in perturbed))
    data = np.stack([*crops, crops[0][:, ::-1, :]])
    tensor = torch.tensor(data, device="cuda", dtype=torch.float32).permute(0, 3, 1, 2)
    mean = torch.tensor([123.675, 116.28, 103.53], device="cuda")[None, :, None, None]
    std = torch.tensor([58.395, 57.12, 57.375], device="cuda")[None, :, None, None]
    maps = hr((tensor - mean) / std)
    raw = soft_coordinates(maps).cpu().numpy().astype(float) * 4
    raw[3] = raw[3, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
    raw[3, :, 0] = 191 - raw[3, :, 0]
    # The flipped crop uses the same affine after swapping back left/right.
    af = np.array([*af, af[0]])
    a, plus, minus, flip = raw * af[:, None, 2:] + af[:, None, :2]
    kp = np.array(chosen["keypoints"])
    cross = L(a, kp) * 100 / ds
    flipped = L(a, flip) * 100 / ds
    jitter = (L(a, plus) + L(a, minus)) * 50 / ds
    return dict(
        hrnet=a.tolist(),
        plus=plus.tolist(),
        minus=minus.tolist(),
        flip_xy=flip.tolist(),
        peaks=maps[0].amax(dim=(1, 2)).cpu().tolist(),
        det_size=float(ds),
        cross=float(cross.mean()),
        flip=float(flipped.mean()),
        jitter=float(jitter.mean()),
    )


class Gate:
    def __init__(self):
        self.net = det_model().requires_grad_(False)
        self.hr = (
            load_model(MODELS / "pose_hrnet.py", MODELS / "hrnet.pth")
            .eval()
            .requires_grad_(False)
            .cuda()
        )

    @torch.no_grad()
    def __call__(self, im, blocked, target=P):
        detections = []
        test = {}
        if not blocked:
            pred = self.net([torchvision.transforms.functional.to_tensor(im).cuda()])[0]
            pred = {k: v.cpu().numpy() for k, v in pred.items()}
            for i, score in enumerate(pred["scores"]):
                if score < 0.3 or pred["labels"][i] != 1:
                    continue
                x, y, x2, y2 = map(float, pred["boxes"][i])
                detections.append(
                    dict(
                        score=float(score),
                        box=[x, y, x2 - x, y2 - y],
                        keypoints=pred["keypoints"][i, :, :2].tolist(),
                    )
                )
        selected = [d for d in detections if d["score"] >= 0.8]
        if selected:
            test = calc(self.hr, im, target, selected[0])
        status, reasons = classify(blocked, len(selected), test)
        result = dict(
            status=status,
            reasons=reasons,
            blocked=bool(blocked),
            person_count=len(selected) if not blocked else None,
            detections=detections,
            **test,
        )
        if status == "stable":
            result.update(
                pose_errors(target["coco17_512"], test["hrnet"], target["bbox_512"])
            )
            result["pixel"] = result["nme"] * target["person_size_px"] / 100
            result["score"] = -C["reward_scale"] * result["pixel"] / 512
        return result
