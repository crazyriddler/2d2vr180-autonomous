"""workers/gs_render.py against gsplat's own reference in PyTorch (gsplat/cuda/_torch_impl.py, which gsplat's tests compare with its
CUDA kernels): the same splats land on the same pixels with the same shape and depth. Needs a clone of nerfstudio-project/gsplat
at the version of the renderer (v1.5.3)."""

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engines"))


@pytest.fixture(scope="module")
def reference(upstream):
    where = upstream / "gsplat" / "gsplat" / "cuda" / "_torch_impl.py"
    if not where.is_file():
        pytest.skip("no clone of gsplat")
    spec = importlib.util.spec_from_file_location("gsplat_torch_impl", where)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def splats(torch, n=900):
    g = torch.Generator().manual_seed(4)
    r = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)                        # noqa: E731
    means = (r(n, 3) - 0.5) * torch.tensor([5.0, 4.0, 2.5], dtype=torch.float64)            # many of them out of the picture
    return means, torch.randn(n, 4, generator=g, dtype=torch.float64), 0.002 + 0.2 * r(n, 3) ** 3, 1 - 0.8 * r(n) ** 6, r(n, 3)


def test_the_same_pixels_as_gsplat(reference):
    import torch
    from test_gs_render import camera

    import gs_render

    means, quats, scales, opacity, colours = parts = [x.requires_grad_() for x in splats(torch)]
    K, w2c, h, w = camera()
    covars = reference._quat_scale_to_covar_preci(quats, scales, compute_preci=False)[0]
    radii, where, depths, conics, _ = reference._fully_fused_projection(means, covars, w2c[None], K[None], w, h, near_plane=0.02)
    # its kernels, pixel by pixel: front to back, done just before the light that is left falls under 1/10000
    y, x = torch.meshgrid(torch.arange(h, dtype=means.dtype) + 0.5, torch.arange(w, dtype=means.dtype) + 0.5, indexing="ij")
    out, light = torch.zeros(h, w, 5, dtype=means.dtype), torch.ones(h, w, dtype=means.dtype)
    done = torch.zeros(h, w, dtype=torch.bool)
    for i in depths[0].argsort().tolist():
        if not radii[0, i].all():
            continue
        dx, dy, (p, q, s) = where[0, i, 0] - x, where[0, i, 1] - y, conics[0, i]
        a = (opacity[i] * torch.exp(-0.5 * (p * dx * dx + s * dy * dy) - q * dx * dy)).clamp(max=0.999)
        kept = a >= 1 / 255
        done = done | (kept & (light * (1 - a) <= 1e-4))
        a = torch.where(kept & ~done, a, 0.0)
        out = out + (light * a)[..., None] * torch.cat([colours[i], a.new_ones(1), depths[0, i][None]])
        light = light * (1 - a)
    mine = torch.cat([v if v.ndim == 3 else v[..., None] for v in gs_render.draw(*parts, K, w2c, h, w)], 2)
    assert 0.3 < mine[..., 3].mean() < 0.95 and done.any()
    assert torch.allclose(mine, out, atol=1e-9)
    one, two = (torch.autograd.grad((v ** 2).sum(), parts) for v in (mine, out))
    for a, b in zip(one, two):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-6)
