"""Draws Gaussian splats, and lets the error of the drawing flow back to them.

``render`` uses gsplat (CUDA kernels, milliseconds per picture). Where gsplat cannot run (no CUDA, or its kernels do not
load) the same picture comes from plain PyTorch: every splat becomes the pixels it touches, those are sorted by pixel and
depth, and added up. It is much slower, and good for tests and as a last resort.
Both follow gsplat's conventions: the centre of the first pixel is at (0.5, 0.5), every splat is a little wider than it is
(BLUR), a pixel's share is opacity · exp(-d²/2), at most 0.999, shares under 1/255 are left out, and a pixel is done just before
the splat that would let through less than 1/10000. Colours come out already multiplied by the coverage.
"""

import math

import torch

ENGINE = None           # "gsplat" or "torch"; chosen at the first drawing
BLUR = 0.3              # pixels², added to the width of every splat so that none falls between two pixels; the VR player does it too


def engine(device):
    """Which of the two draws on this device."""
    global ENGINE
    if ENGINE is None:
        ENGINE = "torch"
        if torch.device(device).type == "cuda":
            try:
                from gsplat import rasterization

                one = torch.ones(1, 3, device=device)
                rasterization(one * 0 + torch.tensor([0, 0, 1.0], device=device), torch.eye(4, device=device)[:1], one * 0.1,
                              one[:, 0], one, torch.eye(4, device=device)[None], torch.tensor([[[8.0, 0, 8], [0, 8, 8], [0, 0, 1]]],
                                                                                              device=device), 16, 16)
                ENGINE = "gsplat"
            except Exception as e:  # noqa: BLE001 - the slow way works everywhere
                from _protocol import log

                log(f"gsplat cannot draw here ({type(e).__name__}: {str(e)[:200]}); the slow renderer is used")
    return ENGINE


def render(means, quats, scales, opacity, colours, K, w2c, height, width, near=0.02):
    """means (N,3), quats (N,4) w first, scales (N,3) in metres, opacity (N,) 0…1, colours (N,D) of any kind; K (3,3),
    w2c (4,4). → colours (H,W,D), coverage (H,W), depth (H,W): the first and last multiplied by the coverage."""
    if engine(means.device) == "gsplat":
        from gsplat import rasterization

        out, alpha, _ = rasterization(means, quats, scales, opacity, colours, w2c[None], K[None], width, height,
                                      near_plane=near, eps2d=BLUR, render_mode="RGB+D", sh_degree=None, packed=True)
        return out[0, ..., :-1], alpha[0, ..., 0], out[0, ..., -1]
    return draw(means, quats, scales, opacity, colours, K, w2c, height, width, near)


def rotation(q):
    """(N,4) quaternions, w first, any length → (N,3,3)."""
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).unflatten(-1, (3, 3))


def draw(means, quats, scales, opacity, colours, K, w2c, height, width, near=0.02, exact=False):
    """``render`` in plain PyTorch. exact: the splats as wide as they are, and pixels that are never done."""
    cam = means @ w2c[:3, :3].T + w2c[:3, 3]
    ahead = (cam[:, 2] > near).nonzero()[:, 0]
    cam, z = cam[ahead], cam[ahead, 2]
    u, v = K[0, 0] * cam[:, 0] / z + K[0, 2], K[1, 1] * cam[:, 1] / z + K[1, 2]
    # far out of the picture the slant is that of its surroundings: there the projection of a splat's shape is only approximate
    x, y = (torch.minimum(torch.maximum(cam[:, i] / z, (-0.15 * size - K[i, 2]) / K[i, i]), (1.15 * size - K[i, 2]) / K[i, i])
            for i, size in enumerate((width, height)))
    zero = torch.zeros_like(z)
    J = torch.stack([K[0, 0] / z, zero, -K[0, 0] * x / z, zero, K[1, 1] / z, -K[1, 1] * y / z], -1).unflatten(-1, (2, 3))
    M, blur = J @ w2c[:3, :3] @ rotation(quats[ahead]) * scales[ahead, None], 0 if exact else BLUR
    a, b, c = (M[:, 0] ** 2).sum(-1) + blur, (M[:, 0] * M[:, 1]).sum(-1), (M[:, 1] ** 2).sum(-1) + blur
    det = (a * c - b * b).clamp(min=1e-12)
    inverse = torch.stack([c / det, -b / det, a / det], -1)

    # the pixels each splat touches, by size classes
    with torch.no_grad():
        strong = opacity[ahead] * 255 > 1
        reach = torch.sqrt(2 * torch.log((opacity[ahead] * 255).clamp(min=1.0)))     # where its share falls under 1/255
        rx, ry = reach * a.sqrt(), reach * c.sqrt()
        seen = strong & (u + rx > 0) & (u - rx < width) & (v + ry > 0) & (v - ry < height)
        half = torch.maximum(rx, ry).clamp(max=2.0 * max(height, width)) + 0.5
        who, px, py = [], [], []
        limit = 1.0
        while seen.any():
            limit = limit * 1.6 + 0.5
            now = (seen & (half <= limit)).nonzero()[:, 0]
            seen = seen & (half > limit)
            if not len(now):
                continue
            r = math.ceil(limit)
            step = torch.arange(-r, r + 1, device=z.device)
            block = max(1, 2 ** 24 // len(step) ** 2)
            for i in now.split(block):
                x = u[i].floor().long()[:, None, None] + step[None, None]
                y = v[i].floor().long()[:, None, None] + step[None, :, None]
                x, y = torch.broadcast_tensors(x, y)
                dx, dy = x + 0.5 - u[i, None, None], y + 0.5 - v[i, None, None]
                p, q, s = inverse[i, None, None].unbind(-1)
                near_enough = p * dx * dx + 2 * q * dx * dy + s * dy * dy < reach[i, None, None] ** 2
                n, j, k = ((x >= 0) & (x < width) & (y >= 0) & (y < height) & near_enough).nonzero(as_tuple=True)
                who.append(i[n])
                px.append(x[n, j, k])
                py.append(y[n, j, k])
        none = ahead[:0]
        who, px, py = (torch.cat([none, *parts]) for parts in (who, px, py))
        rank = torch.empty_like(ahead)
        rank[z.argsort()] = torch.arange(len(z), device=z.device)
        pixel = py * width + px
        order = (pixel * len(z) + rank[who]).argsort()
        who, px, py, pixel = who[order], px[order], py[order], pixel[order]
        first = torch.ones_like(pixel, dtype=torch.bool)
        first[1:] = pixel[1:] != pixel[:-1]
        group = first.cumsum(0) - 1                         # which of the pixels touched, counted in order

    dx, dy = px + 0.5 - u[who], py + 0.5 - v[who]
    p, q, s = inverse[who].unbind(-1)
    share = (opacity[ahead][who] * torch.exp(-0.5 * (p * dx * dx + 2 * q * dx * dy + s * dy * dy))).clamp(max=0.999)
    # what the splats in front let through: a running sum of logarithms, restarted at every pixel
    through = torch.log1p(-share.double())
    before = through.cumsum(0) - through
    before = before - before[first][group]
    weight = share * torch.exp(before).to(share.dtype)
    if not exact:
        weight = weight * (before.detach() + through.detach() > math.log(1e-4))
    values = torch.cat([colours[ahead][who], torch.ones_like(z[who])[:, None], z[who][:, None]], 1) * weight[:, None]
    out = torch.zeros(height * width, values.shape[1], device=z.device, dtype=values.dtype).index_add(0, pixel, values)
    return out[:, :-2].view(height, width, -1), out[:, -2].view(height, width), out[:, -1].view(height, width)
