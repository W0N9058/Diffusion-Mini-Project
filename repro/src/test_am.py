import torch
from lean import coefficients, em, lean_step, mean_step, residual


def test():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(8231)
    a = (1 - torch.linspace(0.00085**0.5, 0.012**0.5, 1000) ** 2).cumprod(0)
    schedule = coefficients(a, 30)
    assert schedule[0]["index"] == 999 and schedule[-1]["index"] == 0
    # Linear epsilon model. Test VJP orientation and equality to full backprop at initialization.
    W = torch.randn(6, 6) * 0.025 + torch.eye(6) * 0.86
    x = torch.randn(6, requires_grad=True)
    z = x
    path = [x.detach()]
    jac = torch.eye(6)
    for d in schedule:
        h, r, s, q = d["h"], d["r"], d["sigma"], d["q"]
        assert abs(s * s * h - r) < 1e-12
        eps = W @ z
        noise = torch.randn_like(z)
        got = em(z, eps, noise, d)
        ref = (
            z
            + h * (r / h * z / 2 - (r / h + s * s) * eps / (2 * q))
            + s * h**0.5 * noise
        )
        torch.testing.assert_close(got, ref)
        z = got
        path.append(z.detach())
        jac = ((1 + r / 2) * torch.eye(6) - r / q * W) @ jac
    target = torch.randn(6)
    R = -5 * torch.linalg.norm(z - target) / 512
    full, terminal = torch.autograd.grad(-R, (x, z))
    adj = terminal
    for k in reversed(range(30)):
        current = path[k].requires_grad_(True)
        d = schedule[k]
        adj = lean_step(current, W @ current, adj, d)
        eps0 = W @ current.detach()
        eps = eps0 + 0.01
        explicit = (mean_step(current, eps, d) - mean_step(current, eps0, d)) / (
            d["h"] * d["sigma"]
        ) + d["sigma"] * adj
        torch.testing.assert_close(residual(eps, eps0, adj, d), explicit)
    torch.testing.assert_close(adj, full)
    torch.testing.assert_close(adj, jac.T @ terminal)
    # Cost direction test for a controllable translation with identity base Jacobian.
    u = torch.zeros(2, requires_grad=True)
    x = torch.tensor([1.0, 0.0])
    reward = lambda y: -5 * y.norm() / 512
    a = -torch.autograd.functional.jacobian(reward, x)
    du = torch.autograd.grad(0.5 * (u + a).square().sum(), u)[0]
    assert reward(x - du) > reward(x)
    print(
        "PASS: eq 6/7/220, sigma, 30-step VJP vs autograd and analytic Jacobian, eq 224, terminal sign, finite endpoints",
        float((full - adj).abs().max()),
    )


if __name__ == "__main__":
    test()
