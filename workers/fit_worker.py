"""Splats fitted to the photo they were made from (2D2VR 3.0) - runtime 'render-cu124' (gsplat).

A network that turns a photo into splats leaves them a little softer than the photo. Here they are drawn from the photo's
own camera, and their colours, opacities and sizes are corrected until the drawing matches the photo at full resolution.
Nothing is invented and no splat moves, so the relief stays as it was measured. Only splats that the photo really shows
are touched: what is behind something else gets no useful signal, and would only collect noise that shows up as soon as
the head moves.

Request: {"splats": in.npz (splat_io.py), "out": out.npz, "image": photo, "mask": null | grey PNG of the size of the
  photo's camera or smaller (then only the part inside counts, over black), "steps": 400, "side": 2560, "pixels": 1500000, "allow_cpu"}
Result: {"outputs": {"splats": out.npz | null}, "stats": {"db_before", "db_after", "learned", ...}}
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _protocol import cap_vram, emit, free, log, progress, run, torch_env, vram_peak_mib  # noqa: E402

MOST = 0.3              # the logarithm by which a size may change
RATE = {"colour": 0.008, "opacity": 0.03, "size": 0.015}


def decibels(a, b, where=None):
    d = (a - b) ** 2
    return -10 * math.log10(max(1e-10, float((d if where is None else d[where]).mean())))


class Photo:
    """The photo, its camera, and its drawing with the splats."""

    def __init__(self, rgb, mask, camera, side, device, torch):
        """rgb (H,W,3) uint8; mask (h,w) uint8 or None; camera: of the splats' file, in pixels of its own size."""
        import torch.nn.functional as F

        k = min(1.0, side / max(camera["width"], camera["height"]))
        self.w, self.h = max(8, round(camera["width"] * k)), max(8, round(camera["height"] * k))
        size, self.torch = (self.h, self.w), torch
        take = lambda x: F.interpolate(torch.from_numpy(x.copy()).to(device).float()[None] / 255, size, mode="bilinear",   # noqa: E731
                                       antialias=True, align_corners=False)[0].clamp(0, 1)
        self.want = take(rgb.transpose(2, 0, 1)).permute(1, 2, 0)
        self.mask = None if mask is None else take(mask[None])[0]
        if mask is not None:
            self.want = self.want * self.mask[..., None]
        sx, sy = self.w / camera["width"], self.h / camera["height"]
        self.K = torch.tensor([[camera["fx"] * sx, 0, camera["cx"] * sx], [0, camera["fy"] * sy, camera["cy"] * sy], [0, 0, 1]],
                              dtype=torch.float32, device=device)

    def windows(self, pixels, chance):
        """Pieces of the picture that cover it, in a random order and from a random start."""
        rows, cols = (max(1, math.ceil(v / math.sqrt(pixels))) for v in (self.h, self.w))
        h, w = math.ceil(self.h / rows), math.ceil(self.w / cols)
        y0, x0 = (chance.randrange(v) if n > 1 else 0 for v, n in ((h, rows), (w, cols)))
        cells = [(max(0, r * h - y0), min(self.h, (r + 1) * h - y0), max(0, c * w - x0), min(self.w, (c + 1) * w - x0))
                 for r in range(rows + (y0 > 0)) for c in range(cols + (x0 > 0))]
        cells = [c for c in cells if c[1] - c[0] > 16 and c[3] - c[2] > 16
                 and (self.mask is None or self.mask[c[0]:c[1], c[2]:c[3]].max() > 0)]
        chance.shuffle(cells)
        return cells

    def draw(self, s, piece=None):
        from gs_render import render

        top, bottom, left, right = piece or (0, self.h, 0, self.w)
        K = self.K - self.K.new_tensor([[0, 0, left], [0, 0, top], [0, 0, 0]])
        return render(s["means"], s["quats"], s["scales"], s["opacity"], s["colors"], K, self.torch.eye(4, device=K.device),
                      bottom - top, right - left)

    def shows(self, s):
        """Which splats the photo shows (N,) bool: nothing opaque is in front of their centre."""
        torch = self.torch
        with torch.no_grad():
            _, cover, depth = self.draw(s)
            z = s["means"][:, 2]
            u, v = ((s["means"][:, i] / z.clamp(min=1e-6) * self.K[i, i] + self.K[i, 2]).floor().long() for i in (0, 1))
            inside = (z > 0) & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
            at = v.clamp(0, self.h - 1) * self.w + u.clamp(0, self.w - 1)
            front = (depth / cover.clamp(min=1e-3)).view(-1)[at]
            return inside & (z < 1.01 * front + 0.5 * s["scales"].amax(1)) & (cover.view(-1)[at] > 0.3)


def fit(s, photo, steps, pixels, torch, seed=0, tick=lambda i, n: None):
    """Corrects the splats (dict of tensors, changed in place) → stats."""
    from train_person import Adam, unlike

    chance, adam = random.Random(seed), Adam()
    shown = photo.shows(s)
    start = {"colour": s["colors"], "opacity": torch.logit(s["opacity"].clamp(1e-4, 1 - 1e-4)), "size": s["scales"].log()}
    change = {k: torch.zeros_like(v, requires_grad=True) for k, v in start.items()}

    def now():
        part = {k: v * (shown[:, None] if v.ndim == 2 else shown) for k, v in change.items()}
        return dict(s, colors=(start["colour"] + part["colour"]).clamp(0, 1), opacity=(start["opacity"] + part["opacity"]).sigmoid(),
                    scales=(start["size"] + MOST * torch.tanh(part["size"] / MOST)).exp())

    with torch.no_grad():
        inside = None if photo.mask is None else photo.mask > 0.02
        first = decibels(photo.draw(s)[0], photo.want, inside)
    cells = []
    for i in range(steps):
        cells = cells or photo.windows(pixels, chance)
        piece = cells.pop()
        top, bottom, left, right = piece
        out, cover, _ = photo.draw(now(), piece)
        want = photo.want[top:bottom, left:right]
        loss = 0.8 * (out - want).abs().mean() + 0.2 * unlike(out, want).mean() + 1e-3 * (change["opacity"] ** 2).mean()
        if photo.mask is not None:
            loss = loss + 0.2 * (cover - photo.mask[top:bottom, left:right]).abs().mean()
        loss.backward()
        slower = 1.0 if i < 0.7 * steps else 0.3
        for k, v in change.items():
            adam.step(k, v, RATE[k] * slower)
        tick(i + 1, steps)
    with torch.no_grad():
        s.update(now())
        last = decibels(photo.draw(s)[0], photo.want, inside)
    return {"db_before": round(first, 2), "db_after": round(last, 2), "learned": int(shown.sum()), "steps": steps, "size": [photo.w, photo.h]}


def main(req):
    import torch

    env = torch_env(torch)
    if not env["cuda_available"] and not req.get("allow_cpu", False):
        emit("error", code="cuda_unavailable", message="This engine needs an NVIDIA graphics card (CUDA).")
        sys.exit(1)
    device = torch.device("cuda" if env["cuda_available"] else "cpu")
    if device.type == "cuda":
        cap_vram(torch, 0.92)
    make(req, device, torch)


def make(req, device, torch):
    import numpy as np
    import splat_io
    from PIL import Image
    from pictures import read_picture

    progress(0.02, "fitting the splats to the photo")
    made = splat_io.load(req["splats"])
    rgb, mask = read_picture(req["image"]), None
    if req.get("mask"):
        with Image.open(req["mask"]) as im:
            mask = np.array(im.convert("L"))
    side, steps, stats = int(req.get("side", 2560)), int(req.get("steps", 400)), None
    while stats is None:
        try:
            s = {k: torch.from_numpy(made[k]).to(device) for k in ("means", "scales", "quats", "colors", "opacity")}
            stats = fit(s, Photo(rgb, mask, made["camera"], side, device, torch), steps, int(req.get("pixels", 1_500_000)), torch,
                        tick=lambda i, n: progress(0.05 + 0.9 * i / n, f"fitting the splats to the photo, {i} of {n}") if i % 20 == 0 else None)
        except torch.cuda.OutOfMemoryError:
            if side <= 1280:
                raise
            side = round(side * 0.75)
        if stats is None:                                       # outside the handler, which holds on to the memory
            s = None
            free(torch)
            log(f"not enough free GPU memory; the photo is compared at {side} pixels")
    better = stats["db_after"] > stats["db_before"] + 0.1
    log(f"seen from the photo's place the splats matched it at {stats['db_before']} dB and now at {stats['db_after']} dB"
        + ("" if better else "; they are left as they were"))
    if better:
        splat_io.save(req["out"], dict(s, provenance=made["provenance"]), made["camera"], dict(made["meta"], fit=stats))
    progress(1.0, "done")
    emit("result", outputs={"splats": req["out"] if better else None}, stats=stats, vram_peak_mib=vram_peak_mib(torch))


if __name__ == "__main__":
    run(main)
