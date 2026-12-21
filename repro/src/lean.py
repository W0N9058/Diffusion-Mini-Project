"""Lean Adjoint Matching, VP epsilon-prediction. Paper v5 eqs. 7, 37-39, 220, 222, 224."""

import math

import torch


def coefficients(alpha_bar, n):
    # generation k increases while the native noise index decreases
    indices = (
        torch.linspace(len(alpha_bar) - 1, 0, n, dtype=torch.float64).round().long()
    )
    A = alpha_bar.detach().cpu().double()[indices].tolist() + [1.0]
    assert len(set(indices.tolist())) == n and all(
        0 < a < b <= 1 for a, b in zip(A, A[1:])
    )
    result = []
    for k, i in enumerate(indices.tolist()):
        a = A[k]
        r = (A[k + 1] - a) / a
        q = math.sqrt(1 - a)
        result.append(
            dict(
                k=k,
                index=i,
                A=a,
                A_next=A[k + 1],
                r=r,
                q=q,
                h=1 / n,
                sigma=math.sqrt(n * r),
            )
        )
    return result


def mean_step(z, eps, d):
    return z + d["r"] * (0.5 * z - eps / d["q"])


def em(z, eps, noise, d):
    return mean_step(z, eps, d) + math.sqrt(d["r"]) * noise


def lean_step(z, eps, a_next, d):
    # VJP of z + h*b_base at stored z_k. Rescale the incoming vector to use the FP16 exponent range.
    factor = 1.0 / a_next.norm().clamp_min(1.0e-16)
    v = torch.autograd.grad(mean_step(z, eps, d), z, a_next * factor)[0]
    return (v / factor).detach()


def residual(eps, eps0, adj, d):
    # u=(b_theta-b_0)/sigma. Signs agree with r=Reward, terminal cost g=-r.
    return d["sigma"] * (adj.detach() - (eps - eps0.detach()) / d["q"])


def norm_all(xs):
    return torch.stack([x.detach().float().norm() for x in xs]).norm()
