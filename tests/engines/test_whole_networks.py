"""Whole networks of the app's own code, with random numbers instead of their weights, from the picture to the result: what
matters is that they run where and in the precision that each device asks for (on a card, 16 bits)."""

import infinisplat_net as isn
import matte
import numpy as np
import torch
from imaginary_card import DEV


def numbers(shapes):
    """Something for every tensor, without the room that the real ones take."""
    return {k: torch.full((), 0.01 if len(shape) > 1 else 0.5).expand(tuple(shape)) for k, shape in shapes.items()}


def test_infinisplat(monkeypatch):
    weights = numbers({k: v.shape for k, v in isn.empty().state_dict().items()})
    monkeypatch.setattr(torch, "load", lambda *a, **kw: weights)
    monkeypatch.setattr(isn, "checkpoint_parts", lambda s: s)
    net = isn.load("x", torch.device(DEV))
    assert {p.device.type for p in net.parameters()} == {DEV}
    image, depth = torch.rand(1, 3, 96, 128, device=DEV), torch.rand(96, 128, device=DEV) + 1
    xy, near = isn.prompts(depth, torch.ones_like(depth, dtype=torch.bool), n=200)
    yx = isn.pixel_grid(20, 30, DEV)
    with torch.inference_mode():
        z = net.depth.query(net.depth.encode(image, xy, near), yx)
        raw = net.head.query(net.image.encode(image), yx)
    for x, shape in ((z, (600,)), (raw, (600, 14))):
        assert x.shape == shape and x.dtype == torch.float32 and x.device.type == DEV and torch.isfinite(x).all()


def test_birefnet(monkeypatch, checkpoints):
    from triposplat_model import BiRefNet

    # not all the same number: the network would then look for pixels very far from the picture
    chance = torch.Generator().manual_seed(0)
    weights = {k: torch.randn(v[1], generator=chance) * 0.02 if len(v[1]) > 1 else torch.full(v[1], 0.5)
               for k, v in checkpoints["birefnet"]["tensors"].items()}
    monkeypatch.setattr(BiRefNet, "load_safetensors", lambda self, path: self.load_state_dict(weights, strict=False))
    monkeypatch.setattr(matte, "SIDE", 256)
    cut = matte.Matte("x", torch.device(DEV))
    assert cut.dtype == (torch.float16 if DEV == "cuda" else torch.float32)
    noise = np.random.default_rng(0)
    out = list(cut.run([noise.integers(0, 255, (120, 90, 3), np.uint8) for _ in range(3)]))
    assert len(out) == 3 and all(a.shape == (120, 90) and c.shape == (120, 90, 3) for a, c in out)
    alpha = cut.closely(torch.rand(1, 3, 120, 90, device=DEV))
    assert alpha.shape == (1, 1, 120, 90) and alpha.device.type == DEV and torch.isfinite(alpha).all()
