"""views_sheet.png: a result drawn from the photo's own place and from a few places around it, to judge the 3D at a
glance. On the graphics card when the renderer is installed, else with the app's own simple renderer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..render import orbit_c2w, render_pinhole
from ..scene import Camera, GaussianScene
from .base import BackendError, run_worker

RENDERER = "render-cu124"
# "head": how the head moves (metres; x right, y down); "around": degrees around the subject (to the right, up)
PLACES = [("the photo", "head", (0, 0, 0)), ("head 15 cm left", "head", (-0.15, 0, 0)), ("head 15 cm right", "head", (0.15, 0, 0)),
          ("head 10 cm up", "head", (0, -0.10, 0)), ("15° from the left", "around", (15, 0)), ("15° from the right", "around", (-15, 0))]


def cameras(cam: Camera, subject: float, side: int = 480) -> list[tuple[str, dict]]:
    """The places as cameras, their pictures at most ``side`` pixels; ``subject``: metres to what is looked at."""
    s = min(1.0, side / max(cam.width, cam.height))
    base = {"width": max(8, round(cam.width * s)), "height": max(8, round(cam.height * s)), "fx": cam.fx * s,
            "fy": cam.fy * s, "cx": cam.cx * s, "cy": cam.cy * s}
    out = []
    for name, how, v in PLACES:
        c2w = np.eye(4)
        if how == "head":
            c2w[:3, 3] = v
        else:
            c2w = orbit_c2w(np.array([0, 0, subject]), subject, *v)
        out.append((name, {**base, "c2w": np.asarray(cam.c2w @ c2w).tolist()}))
    return out


def draw(ctx, ply: Path, scene: GaussianScene, cams: list[dict], work: Path, script: str, log) -> list[np.ndarray]:
    """The pictures those cameras see, (H,W,3) uint8 each."""
    try:
        if not ctx.runtimes.is_installed(RENDERER):
            raise BackendError("the renderer is not installed")
        run_worker(ctx.runtimes.python(RENDERER), script, {"ply": str(ply), "views": cams, "out_dir": str(work / "sheet"), "batch": 6},
                   work, lambda v, m: None, lambda: False, env=ctx.runtimes.worker_env(RENDERER), timeout_s=600)
        out = []
        for i in range(len(cams)):
            with np.load(work / "sheet" / f"view_{i:06d}.npz") as z:
                out.append(z["rgb"])
        return out
    except (BackendError, OSError, KeyError) as e:
        log(f"the views sheet is drawn without the graphics card ({str(e).splitlines()[0][:160]})")
    if len(scene) > 1_000_000:                              # enough for small pictures
        keep = np.sort(np.random.default_rng(0).choice(len(scene), 1_000_000, replace=False))
        few = scene.subset(keep)
        few.scales = few.scales * np.float32(np.sqrt(len(scene) / len(keep)))
        scene = few
    return [render_pinhole(scene, np.array(c["c2w"]), *(c[k] for k in ("width", "height", "fx", "fy", "cx", "cy"))).rgb for c in cams]


def views_sheet(ctx, ply: Path, scene: GaussianScene, subject: float, work: Path, path: Path, script: str, log) -> Path:
    from PIL import Image, ImageDraw

    places = cameras(scene.cameras[0], subject)
    pictures = draw(ctx, ply, scene, [c for _, c in places], work, script, log)
    h, w = pictures[0].shape[:2]
    rows = 1 if w < 0.8 * h else 2
    cols, top = -(-len(pictures) // rows), 18
    page = Image.new("RGB", (w * cols, (h + top) * rows), (24, 24, 24))
    pen = ImageDraw.Draw(page)
    for i, ((name, _), picture) in enumerate(zip(places, pictures)):
        x, y = i % cols * w, i // cols * (h + top)
        pen.text((x + 6, y + 3), name, fill=(235, 235, 235))
        page.paste(Image.fromarray(picture), (x, y + top))
    page.save(path)
    return path
