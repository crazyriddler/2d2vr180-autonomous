"""workers/gs_render.py: the plain PyTorch renderer against the sum written out in full, as gsplat's kernels do it."""

import math

import pytest
import torch

import gs_render


@pytest.fixture(autouse=True)
def plain(monkeypatch):
    monkeypatch.setattr(gs_render, "ENGINE", "torch")


def scene(n=60, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g, dtype=dtype)                        # noqa: E731
    means = (r(n, 3) - 0.5) * torch.tensor([1.6, 1.2, 1.0], dtype=dtype)
    quats = torch.randn(n, 4, generator=g, dtype=dtype)
    return means, quats, 0.01 + 0.12 * r(n, 3), 0.05 + 0.94 * r(n), r(n, 4)


def camera(dtype=torch.float64):
    a = 0.3
    w2c = torch.tensor([[math.cos(a), 0, math.sin(a), 0.1], [0, 1, 0, -0.05], [-math.sin(a), 0, math.cos(a), 2.2], [0, 0, 0, 1]],
                       dtype=dtype)
    return torch.tensor([[50.0, 0, 24], [0, 52.0, 17], [0, 0, 1]], dtype=dtype), w2c, 34, 48


def in_full(means, quats, scales, opacity, colours, K, w2c, h, w, exact=False):
    """Every splat at every pixel, front to back (persp_proj, add_blur and rasterize_to_pixels_3dgs_fwd_kernel of gsplat 1.5.3)."""
    cam = means @ w2c[:3, :3].T + w2c[:3, 3]
    out, light = torch.zeros(h, w, colours.shape[1] + 2, dtype=means.dtype), torch.ones(h, w, dtype=means.dtype)
    y, x = torch.meshgrid(torch.arange(h, dtype=means.dtype) + 0.5, torch.arange(w, dtype=means.dtype) + 0.5,
                          indexing="ij")
    done = torch.zeros(h, w, dtype=torch.bool)
    for i in cam[:, 2].argsort().tolist():
        X, Y, Z = cam[i]
        if Z <= 0.02:
            continue
        X_, Y_ = (Z * (v / Z).clamp((-c - 0.15 * n) / f, (n - c + 0.15 * n) / f)
                  for v, n, f, c in ((X, w, K[0, 0], K[0, 2]), (Y, h, K[1, 1], K[1, 2])))
        J = torch.stack([torch.stack([K[0, 0] / Z, 0 * Z, -K[0, 0] * X_ / Z ** 2]), torch.stack([0 * Z, K[1, 1] / Z, -K[1, 1] * Y_ / Z ** 2])])
        R = w2c[:3, :3] @ gs_render.rotation(quats[i:i + 1])[0]
        cov = J @ R @ torch.diag(scales[i] ** 2) @ R.T @ J.T + (0 if exact else 0.3) * torch.eye(2, dtype=means.dtype)
        d = torch.stack([x - (K[0, 0] * X / Z + K[0, 2]), y - (K[1, 1] * Y / Z + K[1, 2])], -1)
        a = (opacity[i] * torch.exp(-0.5 * (d @ torch.linalg.inv(cov) * d).sum(-1))).clamp(max=0.999)
        a = torch.where(a < 1 / 255, torch.zeros_like(a), a)
        if not exact:
            done = done | ((a > 0) & (light * (1 - a) <= 1e-4))
            a = torch.where(done, torch.zeros_like(a), a)
        out = out + (light * a)[..., None] * torch.cat([colours[i], torch.ones(1, dtype=a.dtype), Z[None]])
        light = light * (1 - a)
    return out[..., :-2], out[..., -2], out[..., -1]


def test_the_picture_and_its_gradients():
    parts = [x.requires_grad_() for x in scene()]
    K, w2c, h, w = camera()
    mine, full = gs_render.render(*parts, K, w2c, h, w), in_full(*parts, K, w2c, h, w)
    for a, b in zip(mine, full):
        assert torch.allclose(a, b, atol=1e-9)
    assert mine[1].max() > 0.9 and mine[1].min() < 0.2
    g = torch.Generator().manual_seed(1)
    weights = [torch.rand(x.shape, generator=g, dtype=x.dtype) for x in mine]
    one = torch.autograd.grad(sum((a * b).sum() for a, b in zip(mine, weights)), parts)
    two = torch.autograd.grad(sum((a * b).sum() for a, b in zip(full, weights)), parts)
    for a, b in zip(one, two):
        assert torch.allclose(a, b, atol=1e-7, rtol=1e-6)


def test_nothing_ahead_is_an_empty_picture():
    means, quats, scales, opacity, colours = scene(5)
    K, w2c, h, w = camera()
    means = means.requires_grad_()
    rgb, alpha, depth = gs_render.render(means - torch.tensor([0, 0, 50.0]), quats, scales, opacity, colours, K, w2c, h, w)
    assert rgb.shape == (h, w, 4) and not rgb.any() and not alpha.any() and not depth.any()
    rgb.sum().backward()
    assert not means.grad.any()
    assert not gs_render.render(*scene(5)[:3], torch.full((5,), 1e-3, dtype=torch.float64), colours, K, w2c, h, w)[1].any()


@pytest.mark.parametrize("exact", [False, True])
def test_large_tiny_opaque_and_far_out_splats(exact):
    dtype = torch.float64
    means = torch.tensor([[0, 0, 0], [0.1, 0.1, -0.5], [-0.3, 0, 0.4], [0.3, -0.2, 0.1], [0.3, -0.2, 0.2], [2.5, 0.1, 0.3]], dtype=dtype)
    scales = torch.tensor([[2.0, 2, 2], [1e-4, 1e-4, 1e-4], [0.5, 0.01, 0.3], [0.1, 0.1, 0.1], [0.3, 0.3, 0.1], [0.2, 0.8, 1.5]], dtype=dtype)
    quats = torch.tensor([[1.0, 0, 0, 0]] * 5 + [[0.8, 0.1, 0.5, 0.2]], dtype=dtype)
    opacity, colours = torch.tensor([0.5, 1.0, 0.8, 0.95, 1.0, 0.9], dtype=dtype), torch.eye(6, dtype=dtype)
    parts = [x.requires_grad_() for x in (means, quats, scales, opacity, colours)]
    mine = gs_render.draw(*parts, *camera(), exact=exact)
    full = in_full(*parts, *camera(), exact=exact)
    for a, b in zip(mine, full):
        assert torch.allclose(a, b, atol=1e-9)
    one, two = (torch.autograd.grad(sum((x ** 2).sum() for x in out), parts) for out in (mine, full))
    for a, b in zip(one, two):
        assert torch.allclose(a, b, atol=1e-7, rtol=1e-6)
    assert mine[0][..., 1].max() == 0 if exact else mine[0][..., 1].max() > 0.1             # the tiny one is only seen widened
