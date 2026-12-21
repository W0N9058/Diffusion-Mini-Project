from types import MethodType

import torch
import torch.nn.functional as F
from common import CTRL, RUN, C, Gate, P, pipeline, write
from evaluate_hrnet import soft_coordinates
from lean import coefficients, em, lean_step, norm_all, residual
from PIL import Image


def cast_head(self, x):
    # FP32 master weights preserve small Adam updates. Cast back to the trunk activation dtype.
    return F.conv2d(x.float(), self.weight, self.bias).to(x.dtype)


class Pilot:
    def __init__(self):
        self.pipe = p = pipeline()
        self.gate = Gate()
        p.vae.float().enable_gradient_checkpointing()
        self.cn = cn = p.controlnet
        assert len(cn.controlnet_down_blocks) == 12
        cn.requires_grad_(False)
        cn.controlnet_down_blocks.float().requires_grad_(True)
        cn.controlnet_mid_block.float().requires_grad_(True)
        for m in [*cn.controlnet_down_blocks, cn.controlnet_mid_block]:
            assert (
                m.kernel_size == m.stride == (1, 1)
                and m.padding == (0, 0)
                and m.groups == 1
            )
            m.forward = MethodType(cast_head, m)
        self.params = {k: v for k, v in cn.named_parameters() if v.requires_grad}
        assert len(self.params) == 26 and all(
            k.startswith(("controlnet_down_blocks.", "controlnet_mid_block."))
            for k in self.params
        )
        self.base = {k: v.detach().clone() for k, v in self.params.items()}
        assert all(
            t.norm().item() > 0 for n, t in self.base.items() if n.endswith("weight")
        )
        self.initial = norm_all(self.base.values()).item()
        self.target = torch.tensor(P["coco17_512"], device="cuda", dtype=torch.float32)
        with torch.no_grad():
            pos, neg = p.encode_prompt(C["prompt"], "cuda", 1, True, negative_prompt="")
            self.emb = torch.cat([neg, pos], 0)
            self.cond = p.prepare_image(
                image=Image.open(CTRL).convert("RGB"),
                width=512,
                height=512,
                batch_size=1,
                num_images_per_prompt=1,
                device="cuda",
                dtype=torch.float16,
                do_classifier_free_guidance=True,
                guess_mode=False,
            )
        assert torch.equal(self.cond[0], self.cond[1])
        self.schedule = coefficients(p.scheduler.alphas_cumprod, C["n_steps"])
        self.times = [
            torch.tensor(d["index"], device="cuda", dtype=torch.long)
            for d in self.schedule
        ]
        self.opt = torch.optim.AdamW(
            list(self.params.values()), lr=C["lr"], weight_decay=C["weight_decay"]
        )
        self.ntrain = sum(v.numel() for v in self.params.values())
        self.ntotal = sum(v.numel() for v in cn.parameters())
        print(
            "trainable",
            self.ntrain,
            self.ntotal,
            100 * self.ntrain / self.ntotal,
            "initial norm",
            self.initial,
            flush=True,
        )

    def epsilon(self, z, k, base=False):
        x = torch.cat([z, z]).half()
        t = self.times[k]
        kwargs = dict(
            encoder_hidden_states=self.emb,
            controlnet_cond=self.cond,
            conditioning_scale=C["control_scale"],
            return_dict=False,
        )
        if base:
            # Replace all 26 trainable tensors with private frozen originals throughout this call.
            down, mid = torch.func.functional_call(
                self.cn, self.base, (x, t), kwargs, strict=False
            )
        else:
            down, mid = self.cn(x, t, **kwargs)
        eps = self.pipe.unet(
            x,
            t,
            encoder_hidden_states=self.emb,
            down_block_additional_residuals=down,
            mid_block_additional_residual=mid,
            return_dict=False,
        )[0]
        neg, pos = eps.float().chunk(2)
        return neg + C["cfg"] * (pos - neg)

    def decode(self, z):
        return self.pipe.vae.decode(
            z / self.pipe.vae.config.scaling_factor, return_dict=False
        )[0]

    @torch.no_grad()
    def sample(self, seed):
        assert seed >= C["train_seed_lower"]
        gen = torch.Generator(device="cuda").manual_seed(seed)

        def draw():
            return torch.randn(
                (1, 4, 64, 64), device="cuda", dtype=torch.float32, generator=gen
            )

        z = draw()
        path = [z]
        for k, d in enumerate(self.schedule):
            z = em(z, self.epsilon(z, k), draw(), d)
            path.append(z)
        assert len(path) == 31 and not any(v.requires_grad for v in path)
        assert torch.isfinite(torch.stack(path)).all()
        img = self.decode(z)
        img, flags = self.pipe.run_safety_checker(img, "cuda", torch.float16)
        im = self.pipe.image_processor.postprocess(
            img, output_type="pil", do_denormalize=[not flags[0]]
        )[0]
        return path, self.gate(im, bool(flags[0])), im

    def reward(self, z, box):
        # Detached detector geometry; same pixel centers as PIL affine, continuous RGB path.
        x, y, w, h = box
        s = max(w, h * 0.75) * 1.25 / 192
        left, top = x + w / 2 - 96 * s, y + h / 2 - 128 * s
        pixels = (self.decode(z) * 0.5 + 0.5).clamp(0, 1) * 255
        yy, xx = torch.meshgrid(
            torch.arange(256, device=z.device),
            torch.arange(192, device=z.device),
            indexing="ij",
        )
        grid = (torch.stack([xx * s + left, yy * s + top], -1) + 0.5) / 256 - 1
        crop = F.grid_sample(
            pixels,
            grid[None],
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        )
        crop = crop * (grid.abs() <= 1).all(-1)[None, None]
        rgb = (
            crop - z.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
        ) / z.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]
        heat = self.gate.hr(rgb)
        xy = soft_coordinates(heat)[0] * (4 * s) + z.new_tensor([left, top])
        pixel = (xy - self.target).norm(dim=-1).mean()
        return -C["reward_scale"] * pixel / 512, pixel, xy

    def terminal(self, z, gate, check):
        x = z.detach().requires_grad_(True)
        box = gate["detections"][0]["box"]
        R, px, xy = self.reward(x, box)
        grad = torch.autograd.grad(R, x)[0].detach()
        norm = grad.norm()
        assert norm.isfinite() and norm > 0
        stat = dict(
            reward=R.item(),
            pixel=px.item(),
            terminal_norm=norm.item(),
            gate_px=gate["pixel"],
            reward_xy=xy.detach().tolist(),
        )
        if check:
            with torch.no_grad():
                direction = grad / norm
                fd = []
                for h in [0.0005, 0.002, 0.008, 0.0002, 0.001, 0.004, 0.012]:
                    rp = self.reward(z + h * direction, box)[0].item()
                    rm = self.reward(z - h * direction, box)[0].item()
                    slope = (rp - rm) / (2 * h)
                    fd.append(
                        dict(
                            h=h,
                            plus=rp,
                            minus=rm,
                            slope=slope,
                            relative_error=abs(slope / norm.item() - 1),
                        )
                    )
                stat["finite_difference"] = fd
                print("reward gradient check", norm.item(), fd, flush=True)
                write(RUN / "reward_check.json", stat)
                if min(f["relative_error"] for f in fd) >= 0.15:
                    print(
                        "CHECK finite-difference noise; inspect recorded derivative",
                        flush=True,
                    )
        return -grad, stat

    def update(self, path, gate, chosen, first):
        terminal, stats = self.terminal(path[-1], gate, first)
        a = terminal
        norms = [None] * 31
        norms[30] = a.norm()
        targets = {}
        eps0 = {}
        stats["times"] = sorted(chosen)
        for k in reversed(range(30)):
            z = path[k].detach().requires_grad_(True)
            pred = self.epsilon(z, k, True)
            a = lean_step(z, pred, a, self.schedule[k])
            norms[k] = a.norm()
            if k in chosen:
                targets[k] = a
                eps0[k] = pred.detach()
            del pred, z
        norms = torch.stack(norms)
        assert torch.isfinite(norms).all() and norms.min() > 0
        stats["adjoint_norms"] = norms.tolist()
        self.opt.zero_grad(set_to_none=True)
        losses = []
        controls = []
        targetsize = []
        for k in sorted(chosen):
            e = self.epsilon(path[k], k)
            d = self.schedule[k]
            v = residual(e, eps0[k], targets[k], d)
            loss = 0.5 * v.square().sum() / len(chosen)
            losses.append(loss.detach())
            controls.append((d["sigma"] * (e.detach() - eps0[k]) / d["q"]).norm())
            targetsize.append((d["sigma"] * targets[k]).norm())
            loss.backward()
        assert all(v.grad is not None for v in self.params.values())
        assert all(
            v.grad is None
            for m in [
                self.pipe.vae,
                self.pipe.unet,
                self.gate.hr,
                self.pipe.text_encoder,
                self.cn,
            ]
            for v in m.parameters()
            if not v.requires_grad
        )
        if first:
            assert max(controls).item() == 0
        gn = torch.nn.utils.clip_grad_norm_(
            list(self.params.values()), C["grad_clip"], error_if_nonfinite=True
        )
        assert gn > 0
        self.opt.step()
        delta = norm_all([v.detach() - self.base[k] for k, v in self.params.items()])
        assert delta.isfinite() and delta > 0
        stats.update(
            loss=torch.stack(losses).sum().item(),
            param_grad=gn.item(),
            delta=delta.item(),
            relative_delta=delta.item() / self.initial,
            control_norms=torch.stack(controls).tolist(),
            target_norms=torch.stack(targetsize).tolist(),
        )
        if first:
            with torch.no_grad():
                k = min(chosen)
                ref = self.epsilon(path[k], k, True)
                assert torch.equal(ref, eps0[k])
                diff = (self.epsilon(path[k], k) - ref).norm().item()
                assert diff > 0
                stats.update(
                    base_drift_change=0.0,
                    post_update_epsilon_change=diff,
                    modified_tensors=sum(
                        int(not torch.equal(v, self.base[name]))
                        for name, v in self.params.items()
                    ),
                )
        return stats
