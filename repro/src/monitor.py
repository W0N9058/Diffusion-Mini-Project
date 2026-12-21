"""Paired PNDM checks, unchanged Exp 1 generation settings, separate monitor seed bank."""

import sys
import time

import torch
from common import (
    CTRL,
    MODELS,
    MON,
    PLAN,
    RUN,
    C,
    Gate,
    ckpt,
    load_heads,
    pipeline,
    read,
    sha,
    validate_weights,
    write,
)
from PIL import Image


@torch.no_grad()
def main():
    todo = [int(x) for x in sys.argv[1:]]
    assert (
        todo and todo == sorted(set(todo)) and set(todo) <= set(C["checkpoint_steps"])
    )
    validate_weights()
    pipe = pipeline()
    gate = Gate()
    im = Image.open(CTRL).convert("RGB")
    for step in todo:
        load_heads(pipe.controlnet, step)
        path = RUN / "monitor" / f"{step:03d}"
        path.mkdir(parents=True, exist_ok=True)
        tag = (
            sha(ckpt(step))
            if step
            else sha(MODELS / "cn/diffusion_pytorch_model.fp16.safetensors")
        )
        for first in range(0, len(MON), 5):
            seeds = MON[first : first + 5]
            if all((path / f"{s}.json").exists() for s in seeds):
                assert all(read(path / f"{s}.json")["weights"] == tag for s in seeds)
                continue
            due = time.perf_counter()
            result = pipe(
                image=im,
                generator=[torch.Generator(device="cpu").manual_seed(s) for s in seeds],
                **PLAN["params"],
            )
            for s, img, flag in zip(
                seeds, result.images, result.nsfw_content_detected, strict=True
            ):
                row = gate(img, bool(flag))
                outfile = path / f"{s}.png"
                img.save(outfile)
                write(
                    path / f"{s}.json",
                    dict(step=step, seed=s, weights=tag, sha256=sha(outfile), **row),
                )
                print("monitor", step, s, row["status"], row.get("pixel"), flush=True)
            print("batch seconds", time.perf_counter() - due, flush=True)


if __name__ == "__main__":
    main()
