"""Batched baseline, self-pose, ablation and transfer evaluation."""

import argparse

import torch
from common import (
    EXP,
    MODELS,
    PLAN,
    ROOT,
    C,
    Gate,
    S,
    ckpt,
    lam,
    load_heads,
    pid,
    pipeline,
    read,
    sha,
    validate_weights,
    write,
)
from PIL import Image


@torch.no_grad()
def evaluate():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "baseline", "self", "transfer"])
    parser.add_argument("--step", type=int, default=500)
    parser.add_argument(
        "--first-batch",
        action="store_true",
        help="Run only the first five seeds of the first pose",
    )
    opts = parser.parse_args()
    base = opts.mode in ("smoke", "baseline")
    if opts.mode == "transfer":
        assert lam == 5 and opts.step == 500
    if not base:
        assert opts.step in C["checkpoint_steps"][1:] and ckpt(opts.step).is_file(), (
            "Train this checkpoint first"
        )
    poses = {r["id"]: r for r in S["poses"]}
    goals = {
        "smoke": ["E001"],
        "baseline": list(poses),
        "self": [pid],
        "transfer": [k for k in poses if k.startswith("E")],
    }[opts.mode]
    step = 0 if base else opts.step
    model = "base" if base else pid
    label = "base" if base else f"{pid}_L{lam}_{step:03}"
    dest = ROOT / ("smoke" if opts.mode == "smoke" else "samples") / label
    validate_weights()
    pipe = pipeline()
    gate = Gate()
    if not base:
        load_heads(pipe.controlnet, step)
    tag = sha(
        MODELS / "cn/diffusion_pytorch_model.fp16.safetensors" if base else ckpt(step)
    )
    for goal in goals:
        target = poses[goal]
        ctrl = EXP / target["control_file"]
        assert sha(ctrl) == target["control_sha256"]
        image = Image.open(ctrl).convert("RGB")
        folder = dest / goal
        folder.mkdir(exist_ok=True, parents=True)
        for first in range(0, 20, 5):
            seeds = list(range(first, first + 5))
            todo = []
            for seed in seeds:
                record = folder / f"{seed:02}.json"
                path = record.with_suffix(".png")
                if record.exists():
                    row = read(record)
                    assert (
                        row["seed"],
                        row["pose"],
                        row["weights"],
                        row["sha256"],
                    ) == (seed, goal, tag, sha(path))
                else:
                    todo.append(seed)
            if todo:
                result = pipe(
                    image=image,
                    generator=[
                        torch.Generator(device="cpu").manual_seed(s) for s in seeds
                    ],
                    **PLAN["params"],
                )
                for seed, img, blocked in zip(
                    seeds, result.images, result.nsfw_content_detected, strict=True
                ):
                    if seed not in todo:
                        continue
                    row = gate(img, bool(blocked), target)
                    path = folder / f"{seed:02}.png"
                    img.save(path, compress_level=3 if opts.mode == "transfer" else 6)
                    write(
                        path.with_suffix(".json"),
                        dict(
                            model=model,
                            pose=goal,
                            seed=seed,
                            step=step,
                            lam=0 if base else lam,
                            weights=tag,
                            sha256=sha(path),
                            **row,
                        ),
                    )
                    print(
                        label, goal, seed, row["status"], row.get("pixel"), flush=True
                    )
            if opts.mode == "smoke" or opts.first_batch:
                return


if __name__ == "__main__":
    evaluate()
