import fcntl
import platform
import random
import sys
import time

import diffusers
import torch
import torchvision
import transformers
from common import (
    CODE,
    EXP,
    MODELS,
    MON,
    PLAN,
    RUN,
    C,
    P,
    ckpt,
    lam,
    pid,
    read,
    sha,
    validate_weights,
    write,
)
from model import Pilot
from safetensors.torch import save_file


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def head_save(m, n):
    dest = ckpt(n)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in m.params.items()},
        str(tmp),
        metadata={
            "step": str(n),
            "pose": C["pose"],
            "control_sha256": P["control_sha256"],
        },
    )
    tmp.replace(dest)
    print("checkpoint", n, sha(dest), flush=True)


def main():
    lock = (RUN / "train.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert (
        C["pose"] in C["poses"]
        and C["updates"] == (500 if lam == 5 else 100)
        and C["batch"] == 1
        and C["reward_scale"] == lam
    )
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else C["updates"]
    assert limit == 1 or limit in C["checkpoint_steps"][1:]
    replay = RUN / "resume.pt"
    if (RUN / "complete.json").exists():
        print("training already finished")
        return
    validate_weights()
    torch.manual_seed(C["seed_master"])
    m = Pilot()
    seedbank = random.Random(C["seed_master"]).sample(
        range(C["train_seed_lower"], C["train_seed_upper"]), C["max_attempts"]
    )
    reg = random.Random(C["seed_master"] + 1)
    trials = [
        sorted(reg.sample(range(C["n_steps"]), C["n_loss_times"])) for s in seedbank
    ]
    manifest = dict(
        config=C,
        pose=P,
        base=PLAN["base"],
        controlnet=PLAN["controlnet"],
        trainable=m.ntrain,
        total=m.ntotal,
        layer_names=list(m.params),
        initial_norm=m.initial,
        step0_controlnet_sha256=sha(
            MODELS / "cn/diffusion_pytorch_model.fp16.safetensors"
        ),
        weights_manifest_sha256=sha(EXP / "weights.json"),
        plan_sha256=sha(EXP / "plan.json"),
        timesteps=m.schedule,
        monitor=MON,
        versions=dict(
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            python=platform.python_version(),
            torch=torch.__version__,
            torchvision=torchvision.__version__,
            diffusers=diffusers.__version__,
            transformers=transformers.__version__,
        ),
        source={
            f: sha(CODE / f)
            for f in [
                "lean.py",
                "model.py",
                "common.py",
                "train.py",
                "monitor.py",
                "evaluate_hrnet.py",
                "metrics.py",
            ]
        },
    )
    if (RUN / "manifest.json").exists():
        assert manifest == read(RUN / "manifest.json")
    else:
        write(RUN / "manifest.json", manifest)
    start = n = 0
    if replay.exists():
        x = torch.load(replay, weights_only=True, map_location="cpu")
        m.cn.load_state_dict(x["heads"], strict=False)
        m.opt.load_state_dict(x["optim"])
        n = x["n"]
        start = x["attempt"]
        del x
        print("resume", n, start, flush=True)
    else:
        write(
            RUN / "checkpoints/step_000.json",
            dict(
                reference="cn/diffusion_pytorch_model.fp16.safetensors",
                sha256=manifest["step0_controlnet_sha256"],
                step=0,
            ),
        )
    # Atomic per-attempt records. Resume file references the latest completed accepted update.
    if n >= limit:
        assert limit == 1 or ckpt(limit).is_file()
        if n == C["updates"]:
            write(
                RUN / "complete.json",
                dict(steps=n, attempts=start, sha256=sha(ckpt(n))),
            )
        return
    # A forced stop can leave at most four uncommitted updates. Recompute that suffix only.
    prev = 0.0
    for i in range(start, len(seedbank)):
        seed = seedbank[i]
        torch.cuda.reset_peak_memory_stats()
        t = sync()
        path, gate, im = m.sample(seed)
        t1 = sync()
        log = dict(
            attempt=i + 1,
            seed=seed,
            step_before=n,
            status=gate["status"],
            reasons=gate["reasons"],
            sample_seconds=t1 - t,
            gate=gate,
            latent_norms=torch.stack([x.norm() for x in path]).tolist(),
        )
        if gate["status"] == "stable":
            stats = m.update(path, gate, trials[i], n == 0)
            n += 1
            log.update(stats, step=n)
            if n == 1 or n % 50 == 0:
                example = RUN / "train_examples" / f"{n:03d}.png"
                example.parent.mkdir(exist_ok=True)
                im.save(example)
            log["elapsed_with_rejects"] = prev + sync() - t
            prev = 0.0
        else:
            prev += sync() - t
        del path, im
        log.update(
            seconds=sync() - t,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
        write(RUN / "attempts" / f"{i + 1:04d}.json", log)
        print(
            time.strftime("%H:%M:%S"),
            pid,
            i + 1,
            n,
            seed,
            gate["status"],
            {
                k: round(log[k], 7)
                for k in [
                    "pixel",
                    "loss",
                    "terminal_norm",
                    "param_grad",
                    "delta",
                    "seconds",
                    "peak_mib",
                ]
                if k in log
            },
            flush=True,
        )
        if log["status"] == "stable" and (n == 1 or n % 5 == 0 or n == limit):
            if n in C["checkpoint_steps"]:
                head_save(m, n)
            temp = replay.with_suffix(".tmp")
            torch.save(
                dict(
                    n=n,
                    attempt=i + 1,
                    heads={k: v.detach() for k, v in m.params.items()},
                    optim=m.opt.state_dict(),
                ),
                temp,
            )
            temp.replace(replay)
        write(
            RUN / "progress.json",
            dict(
                pose=pid,
                attempt=i + 1,
                step=n,
                limit=limit,
                at=time.time(),
                last=log["status"],
            ),
        )
        if n >= limit:
            if n == C["updates"]:
                write(
                    RUN / "complete.json",
                    dict(steps=n, attempts=i + 1, sha256=sha(ckpt(n))),
                )
            return
    raise RuntimeError("attempt cap reached")


if __name__ == "__main__":
    main()
