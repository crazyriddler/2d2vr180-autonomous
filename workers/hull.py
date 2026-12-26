"""A first solid of the person from their outlines (2D2VR 3.0). PyTorch only.

Every camera says where the person can be. What nearly all of them agree on is carved out of a block of small cubes
(``solid``); its surface, with the colours of the cameras that see it, is where the splats start (``paint``). The same
solid tells which parts of an outline the other cameras do not confirm, a chair cut out in one view only, say: those are
not learned from (``doubts``).

Where the relief of the pictures was measured, their average gives a much closer start than the outlines (``measured``).

A shot is what one camera saw at one instant: {"alpha": (h,w) 0…1, "K" (3,3), "w2c" (4,4), "width", "height": the size K
is for} and, if known, "rgb": (h,w,3) 0…1, "depth": (h,w) metres, 0 where there is none. Pictures may be smaller than
that size.
"""

import torch
import torch.nn.functional as F


def look(x, shot):
    """Points (N,3) → where the shot shows them, from -1 to 1 across the picture (N,2), and their depth (N,)."""
    K, w2c = shot["K"], shot["w2c"]
    cam = x @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    flat = cam[:, :2] / z.clamp(min=1e-6)[:, None]
    size = flat.new_tensor([shot["width"], shot["height"]])
    return (flat * torch.stack([K[0, 0], K[1, 1]]) + K[:2, 2]) / size * 2 - 1, z


def sample(picture, at):
    """Values of a (h,w) or (h,w,C) picture at positions (N,2) from -1 to 1 → (N,) or (N,C)."""
    p = picture[None, None] if picture.ndim == 2 else picture.permute(2, 0, 1)[None]
    out = F.grid_sample(p, at[None, None], mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T
    return out[:, 0] if picture.ndim == 2 else out


def solid(skin, shots, voxel=0.01, agree=0.88, reach=0.4, least=3):
    """Cubes inside the outline of at least ``agree`` of the shots that show them (``least`` shots or more), no further
    than ``reach`` metres from the body's skin (V,3). → {"full": (X,Y,Z) bool, "low": (3,) centre of the first, "voxel"}"""
    low = skin.amin(0) - reach
    count = ((skin.amax(0) + reach - low) / voxel).ceil().long() + 1
    axes = [low[i] + voxel * torch.arange(int(count[i]), device=skin.device) for i in range(3)]
    # near the skin, decided on cubes of about 5 cm
    wide = max(1, round(0.05 / voxel))
    coarse = torch.zeros([int(c) // wide + 1 for c in count], device=skin.device)
    coarse[tuple(((skin - low) / voxel).round().long().div(wide, rounding_mode="floor").T)] = 1
    for _ in range(max(1, round(reach / (wide * voxel)))):
        coarse = F.max_pool3d(coarse[None, None], 3, 1, 1)[0, 0]
    x, y, z = (torch.arange(int(c), device=skin.device) for c in count)
    near = coarse[(x // wide)[:, None, None], (y // wide)[None, :, None], (z // wide)[None, None]] > 0
    at = near.nonzero()
    centres = torch.stack([axes[i][at[:, i]] for i in range(3)], 1)
    inside, shown = centres.new_zeros(len(centres)), centres.new_zeros(len(centres))
    for s in shots:
        where, depth = look(centres, s)
        there = (depth > 0.05) & (where.abs() < 1).all(1)
        inside += there & (sample(s["alpha"], where) > 0.5)
        shown += there
    keep = (shown >= min(least, len(shots))) & (inside >= agree * shown)
    full = torch.zeros_like(near)
    full[tuple(at[keep].T)] = True
    return {"full": full, "low": low, "voxel": voxel}


def surface(block):
    """The cubes with an empty side: centres (N,3) and the way they face (N,3)."""
    full = F.pad(block["full"].float()[None, None], (2,) * 6)
    inner = -F.max_pool3d(-full, (3, 1, 1), 1, (1, 0, 0))
    for size, pad in (((1, 3, 1), (0, 1, 0)), ((1, 1, 3), (0, 0, 1))):
        inner = torch.minimum(inner, -F.max_pool3d(-full, size, 1, pad))
    edge = ((full > 0) & (inner < 1))[0, 0]
    soft = F.avg_pool3d(F.avg_pool3d(full, 3, 1, 1), 3, 1, 1)[0, 0]
    at = edge.nonzero()
    i, j, k = at.T
    slope = torch.stack([soft[i - 1, j, k] - soft[i + 1, j, k], soft[i, j - 1, k] - soft[i, j + 1, k],
                         soft[i, j, k - 1] - soft[i, j, k + 1]], 1)
    return block["low"] + (at - 2) * block["voxel"], F.normalize(slope, dim=1)


def align(shot, x, grain, part=0.6):
    """The relief measured in one picture knows shapes but not distances: puts it as far as the solid, whose surface is
    the points x (N,3), ``grain`` metres apart. The solid touches the real surface at most places and stands before it at
    the hollows, hence not the middle of the differences but ``part`` of the way up. The shot gets "off", how much the
    two shapes differ (metres), and loses its depth when they have nothing to do with each other."""
    seen, where, z = nearest_depth(x, shot, grain)
    d = sample_nearest(shot["depth"], where)
    ok = seen & (d > 0)
    if ok.sum() < 50:
        return dict(shot, depth=None, off=None)
    ratio = (z[ok] / d[ok]).quantile(part) if ok.sum() < 1_000_000 else (z[ok] / d[ok]).median()
    off = float((d[ok] * ratio - z[ok]).abs().median())
    return dict(shot, depth=shot["depth"] * ratio if off < 0.08 else None, off=off)


def sample_nearest(picture, at):
    return F.grid_sample(picture[None, None], at[None, None], mode="nearest", padding_mode="border", align_corners=False)[0, 0, 0]


def measured(block, shots, band=0.02):
    """The mean of the surfaces measured in the pictures (truncated signed distances, Curless and Levoy 1996), inside
    the solid: points (N,3), the way they face (N,3), and how many pictures measured each one (N,)."""
    full, v = F.pad(block["full"].float()[None, None], (3,) * 6), block["voxel"]
    near = F.max_pool3d(full, 5, 1, 2)[0, 0] > 0
    at = near.nonzero()
    x = block["low"] + (at - 3) * v
    total, weight, hits = x.new_zeros(len(x)), x.new_zeros(len(x)), x.new_zeros(len(x))
    for s in shots:
        if s.get("depth") is None:
            continue
        where, z = look(x, s)
        there = (z > 0.05) & (where.abs() < 1).all(1)
        d, inside = sample_nearest(s["depth"], where), sample(s["alpha"], where) > 0.5
        gap = d - z                                                 # before the surface +, behind it -
        hit = there & inside & (d > 0) & (gap > -band)
        w = s.get("weight", 1.0)
        total += w * (hit * gap.clamp(max=band) + (there & ~inside) * band)
        weight += w * (hit | there & ~inside)
        hits += hit
    value = torch.where(weight > 0, total / weight.clamp(min=1e-6), -band)
    field = torch.full(near.shape, band, device=x.device, dtype=x.dtype)
    field[tuple(at.T)] = value
    i, j, k = at.T
    edge = lambda a: a.clamp(1, None)                                                                # noqa: E731
    n = [field[torch.clamp(i + 1, max=near.shape[0] - 1), j, k] - field[edge(i) - 1, j, k],
         field[i, torch.clamp(j + 1, max=near.shape[1] - 1), k] - field[i, edge(j) - 1, k],
         field[i, j, torch.clamp(k + 1, max=near.shape[2] - 1)] - field[i, j, edge(k) - 1]]
    slope = torch.stack(n, 1) / (2 * v)
    steep = slope.norm(dim=1)
    on = (value.abs() < 0.87 * v * steep.clamp(max=1.5)) & (steep > 0.3) & (hits > 0)
    n = slope[on] / steep[on, None]
    return x[on] - n * (value[on] / steep[on])[:, None], n, hits[on]


def nearest_depth(x, shot, grain):
    """Which points (N,3) nothing of the same cloud hides from the camera, for points ``grain`` metres apart (N,) bool;
    where it shows them and how deep."""
    where, z = look(x, shot)
    there = (z > 0.05) & (where.abs() < 1).all(1)
    if not there.any():
        return there, where, z
    cell = max(1.0, 1.6 * grain * float(shot["K"][0, 0] / z[there].median()))
    rows, cols = int(shot["height"] / cell) + 1, int(shot["width"] / cell) + 1
    col, row = (((where + 1) / 2 * where.new_tensor([shot["width"], shot["height"]]) / cell).long()).T
    spot = (row * cols + col)[there]
    front = z.new_full((rows * cols,), torch.inf).scatter_reduce(0, spot, z[there], "amin")
    seen = there.clone()
    seen[there] = z[there] < front[spot] + 2.5 * grain
    return seen, where, z


def paint(x, normals, shots, grain):
    """Colours for the points of a surface from the shots that see them, those that face them most. → colours (N,3),
    (N,) how well they were seen. Points nobody sees take the colour of the nearest one that is seen."""
    total, weight = x.new_zeros(len(x), 3), x.new_zeros(len(x))
    for s in shots:
        seen, where, _ = nearest_depth(x, s, grain)
        eye = -s["w2c"][:3, :3].T @ s["w2c"][:3, 3]
        facing = (F.normalize(eye - x, dim=1) * normals).sum(1).clamp(min=0.05)
        w = seen * facing ** 4 * (sample(s["alpha"], where) > 0.5)
        total += w[:, None] * sample(s["rgb"], where)
        weight += w
    known = weight > 1e-4
    colours = total / weight.clamp(min=1e-9)[:, None]
    if known.any() and not known.all():
        lost, pool = (~known).nonzero()[:, 0], known.nonzero()[:, 0]
        pool = pool[torch.randperm(len(pool), device=x.device)[:20000]]
        for part in lost.split(4096):
            colours[part] = colours[pool[torch.cdist(x[part], x[pool]).argmin(1)]]
    return colours, weight


def shape_of(block, shot, rows, cols):
    """The solid as a camera sees it, (rows,cols) bool."""
    x, _ = surface(block)
    where, z = look(x, shot)
    there = (z > 0.05) & (where.abs() < 1).all(1)
    if not there.any():
        return torch.zeros(rows, cols, dtype=torch.bool, device=x.device)
    # points on every pixel: a cube may be larger than one, so each one is drawn as a square
    at = ((where[there] + 1) / 2 * where.new_tensor([cols, rows]))
    half = 0.5 * block["voxel"] * float(shot["K"][0, 0] / shot["width"] * cols / z[there].median())
    out = torch.zeros(rows * cols, device=x.device)
    steps = torch.linspace(-half, half, max(2, int(2 * half) + 2), device=x.device)
    for dx in steps:
        for dy in steps:
            c, r = (at + torch.stack([dx, dy])).long().T
            ok = (c >= 0) & (c < cols) & (r >= 0) & (r < rows)
            out[r[ok] * cols + c[ok]] = 1
    # the surface seen from outside leaves no holes except single pixels
    out = F.max_pool2d(out.view(1, 1, rows, cols), 3, 1, 1)
    return -F.max_pool2d(-F.pad(out, (1, 1, 1, 1), value=1.0), 3, 1)[0, 0] > 0


def doubts(block, shot, margin=2):
    """Where the outline of a shot (at the size of its alpha) says something the solid does not confirm, more than
    ``margin`` pixels away from the edge: (h,w) bool."""
    here = shot["alpha"] > 0.5
    there = shape_of(block, shot, *here.shape)
    grow = lambda m: F.max_pool2d(m.float()[None, None], 2 * margin + 1, 1, margin)[0, 0] > 0        # noqa: E731
    return (here & ~grow(there)) | (there & ~grow(here))
