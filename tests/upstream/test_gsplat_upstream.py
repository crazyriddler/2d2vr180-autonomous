"""workers/gs_render.py against gsplat (nerfstudio-project/gsplat, the version of the renderer runtime: tag v1.5.3).

- its own reference in PyTorch (gsplat/cuda/_torch_impl.py, which gsplat's tests compare with its CUDA kernels): the same splats land
  on the same pixels with the same shape and depth;
- its Python code as it is, gsplat.rasterization with its checks and its gradients, over kernels for the CPU (gsplat_kernels.py): the
  way the app calls it on a graphics card, down to the learning of a person."""

import math
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "engines")]


@pytest.fixture(scope="module")
def gsplat(upstream):
    if not (upstream / "gsplat" / "gsplat").is_dir():
        pytest.skip("no clone of gsplat")
    for name in ("jaxtyping", "rich"):
        pytest.importorskip(name)
    from gsplat_kernels import Kernels

    where = str(upstream / "gsplat")
    sys.path.insert(0, where)
    backend = types.ModuleType("gsplat.cuda._backend")
    backend._C = Kernels
    sys.modules["gsplat.cuda._backend"] = backend
    try:
        import gsplat
        assert gsplat.__version__ == "1.5.3" and gsplat.__file__.startswith(where)
        yield gsplat
    finally:
        sys.path.remove(where)
        for name in [n for n in sys.modules if n == "gsplat" or n.startswith("gsplat.")]:
            del sys.modules[name]


def splats(torch, n=900, dtype=None):
    g = torch.Generator().manual_seed(4)
    r = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)                        # noqa: E731
    means = (r(n, 3) - 0.5) * torch.tensor([5.0, 4.0, 2.5], dtype=torch.float64)            # many of them out of the picture
    parts = means, torch.randn(n, 4, generator=g, dtype=torch.float64), 0.002 + 0.2 * r(n, 3) ** 3, 1 - 0.8 * r(n) ** 6, r(n, 3)
    return [x.to(dtype or torch.float64).requires_grad_() for x in parts]


def test_the_same_pixels_as_its_reference(gsplat):
    import torch
    from test_gs_render import camera

    import gs_render
    from gsplat.cuda import _torch_impl as reference

    means, quats, scales, opacity, colours = parts = splats(torch)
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


@pytest.mark.parametrize("piece", [(0, 0, 34, 48), (9, 20, 20, 25)])
def test_the_call_that_the_app_makes(gsplat, monkeypatch, piece):
    """A whole picture and a piece of it: what gsplat.rasterization gives, and the way back to the splats and to the camera."""
    import torch
    from gsplat_kernels import Kernels
    from test_gs_render import camera

    import gs_render

    K, w2c, _, _ = camera(torch.float32)
    top, left, h, w = piece
    K = K - torch.tensor([[0, 0, left], [0, 0, top], [0, 0, 0.0]])
    parts, w2c = splats(torch, dtype=torch.float32), w2c.requires_grad_()
    Kernels.called.clear()
    monkeypatch.setattr(gs_render, "ENGINE", "gsplat")
    theirs = gs_render.render(*parts, K, w2c, h, w)
    mine = gs_render.draw(*parts, K, w2c, h, w)
    assert set(Kernels.called) == {"project", "tiles", "offsets", "add up"}
    assert [x.shape for x in theirs] == [(h, w, 3), (h, w), (h, w)] and all(x.dtype == torch.float32 for x in theirs)
    for a, b in zip(theirs, mine):
        assert torch.allclose(a, b, atol=2e-4), float((a - b).abs().max())
    g = torch.Generator().manual_seed(1)
    weights = [torch.rand(x.shape, generator=g) for x in mine]
    one, two = (torch.autograd.grad(sum((a * b).sum() for a, b in zip(out, weights)), [*parts, w2c]) for out in (theirs, mine))
    assert Kernels.called["project back"] == Kernels.called["add up back"] == 1
    for a, b in zip(one, two):
        assert float((a - b).norm() / b.norm()) < 2e-3
    assert two[-1].abs().max() > 1


def test_nothing_ahead(gsplat, monkeypatch):
    import torch
    from test_gs_render import camera

    import gs_render

    monkeypatch.setattr(gs_render, "ENGINE", "gsplat")
    K, w2c, h, w = camera(torch.float32)
    parts = splats(torch, 50, torch.float32)
    out = gs_render.render(parts[0] - torch.tensor([0, 0, 50.0]), *parts[1:], K, w2c, h, w)
    assert not any(x.any() for x in out) and out[0].shape == (h, w, 3)
    sum(x.sum() for x in out).backward()
    assert not any(p.grad.any() for p in parts)


def test_a_person_learns_through_gsplat(gsplat, upstream, monkeypatch):
    """The trainer, step by step: what it does with gsplat's own code is what it does with the reserve renderer."""
    import torch

    monkeypatch.syspath_prepend(str(upstream / "ant-research_4DAnyone"))
    import gs_render
    import test_train_person as t
    import train_person as tp
    from gsplat_kernels import Kernels

    scene, got = t.scene.__wrapped__(), {}
    for engine in ("torch", "gsplat"):
        monkeypatch.setattr(gs_render, "ENGINE", engine)
        person = t.begin(scene)[0]
        torch.manual_seed(7)
        losses, look = [], tp.Trainer.look
        monkeypatch.setattr(tp.Trainer, "look", lambda self, *a: losses.append(look(self, *a)) or losses[-1])
        tp.Trainer(person, scene["cams"], lambda c, f: scene["pics"][c], 40, relief=lambda c, f: scene["depth"][c], limit=20_000).run()
        monkeypatch.setattr(tp.Trainer, "look", look)
        got[engine] = [float(x.detach()) for x in losses], t.quality(person, scene, 112), float(person.filmed.mean())
    (a, db_a, seen_a), (b, db_b, seen_b) = got["torch"], got["gsplat"]
    assert Kernels.called["add up back"] >= len(b) and len(a) == len(b) >= 40
    assert max(abs(x - y) for x, y in zip(a[:5], b[:5])) < 1e-3 and max(abs(x - y) for x, y in zip(a, b)) < 0.03
    assert abs(db_a - db_b) < 0.5 and db_b > 15 and abs(seen_a - seen_b) < 0.02 and math.isfinite(db_b)
