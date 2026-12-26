"""Object engine (2D2VR 3.0): a photo of one thing, or of one animal, as splats from all sides - runtime 'photo-cu128'.

Idol (idol.py) imagines the whole object from one picture, in a cube of its own. The photo then says where the object is, how
big, and what it really looks like:
  1. BiRefNet cuts the subject out; MoGe-3 measures the photo: its lens, and how far the subject is.
  2. Idol makes up to a million splats of the subject, the sides nobody photographed included. It can imagine it several times:
     the one that looks most like the photo stays.
  3. The object is looked at from all around until it looks like the photo (Pose), and put there in metres.
fit_worker.py then corrects the splats that the photo shows.

Request: {"output_dir", "image", "fov_x": null | degrees, "moge_path", "birefnet_path", "denoiser_path", "octree_path", "splats_path",
  "dino_path", "vae_path", "splats": 524288, "steps": 50, "tries": 1, "guidance": 3.0, "seed": 42, "moge_max_side": 1536, "allow_cpu": false}
Result: {"outputs": {"splats": object.npz, "mask": mask.png, "around": around.jpg}, "camera", "count", "report"}
The splats are in the frame of the photo's camera. Provenance: "inferred" what the photo shows, "generated" the rest.
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _protocol import BadInput, cap_vram, emit, free, log, progress, run, torch_env, vram_peak_mib  # noqa: E402
from pictures import fit_side, read_picture, save_jpg, save_png  # noqa: E402

LIGHT = 262_144                             # splats of the object while its place is looked for


# --------------------------------------------------------------------------------------------- the subject on its own

def cut_out(img, path, device, torch):
    """→ the subject's outline (H,W) and its colours (H,W,3), uint8."""
    import matte
    import numpy as np

    cutter = matte.Matte(path, device, log=log)
    rgb = torch.from_numpy(img.copy()).to(device).permute(2, 0, 1)[None].float() / 255
    alpha = cutter.closely(rgb)
    with torch.inference_mode():
        colours = matte.own_colours(rgb, alpha)
        byte = lambda x: x.mul(255).round().byte().cpu().numpy()                                    # noqa: E731
        a, c = byte(alpha[0, 0]), byte(colours[0].permute(1, 2, 0))
    if (a > 127).mean() < 0.002:
        raise BadInput("No clear subject was found in the photo. A 360° object needs one thing or animal that stands out.")
    # what is left of other things far from the subject would become part of the object
    import cv2

    n, lab, st, _ = cv2.connectedComponentsWithStats((a > 100).astype(np.uint8))
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    close = cv2.dilate((lab == big).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(2, round(0.02 * max(a.shape))))
    return np.where(close > 0, a, 0).astype(np.uint8), c


def imagine(req, rgba, judge, device, torch):
    """Idol, one network at a time. rgba: the subject cut out of the photo; judge(splats, camera) → (how far they are from the photo,
    whatever else it knows of them). → the splats of the closest try, in a cube of side 1 with z up; what judge knows of it; notes"""
    import idol

    half, brain = device.type == "cuda", torch.bfloat16 if device.type == "cuda" else torch.float32
    chance = torch.Generator(device=device).manual_seed(int(req.get("seed", 42)))
    count = min(idol.MOST, max(idol.FEWEST, int(req.get("splats", 524_288)))) // idol.EACH
    steps, tries = max(2, int(req.get("steps", 50))), max(1, int(req.get("tries", 1)))
    progress(0.3, "studying the object")
    dino, vae = idol.encoders(req["dino_path"], req["vae_path"], device, brain)
    seen = idol.seen_by(idol.framed(rgba), dino, vae, chance)
    del dino, vae
    free(torch)
    progress(0.35, "loading the object model")
    net, ideas = idol.network(idol.Denoiser, idol.DENOISER, req["denoiser_path"], device, half), []
    for k in range(tries):
        what = "imagining the whole object" + (f", {k + 1} of {tries}" if tries > 1 else "")
        ideas.append(idol.imagine(net, seen, steps, float(req.get("guidance", 3.0)), chance=chance,
                                  tick=lambda i, n: progress(0.38 + 0.37 * (k + i / n) / tries, f"{what}: step {i} of {n}")))
    del net
    free(torch)
    octree = idol.network(idol.Octree, idol.OCTREE, req["octree_path"], device, half)
    painter = idol.network(idol.Splats, idol.SPLATS, req["splats_path"], device, half)
    make = lambda latent, points: painter(octree.scatter(latent, points, chance), latent)          # noqa: E731
    verdicts, light = [], min(count, LIGHT // idol.EACH)
    for k, (latent, camera) in enumerate(ideas):
        progress(0.75 + 0.15 * k / tries, "finding where the photo was taken from")
        verdicts.append(judge(make(latent, light), idol.camera_of(camera)))
    best = min(range(tries), key=lambda k: verdicts[k][0])
    if tries > 1:
        log(f"the object was imagined {tries} times; number {best + 1} looks most like the photo (differences: "
            + ", ".join(f"{v[0]:.3f}" for v in verdicts) + ")")
    s = verdicts[best][1].s if count == light else make(ideas[best][0], count)
    return s, verdicts[best][1:], {"differences": [round(v[0], 4) for v in verdicts], "kept": best + 1}


# -------------------------------------------------------------------------------------------- where the photo saw it from

def looking(yaws, pitches, device, torch):
    """Cameras that look at the cube's centre with the object upright: rotations (n,3,3), x right, y down, z ahead."""
    yaw, pitch = (torch.deg2rad(v.reshape(-1)) for v in torch.meshgrid(
        torch.as_tensor(yaws, dtype=torch.float32, device=device), torch.as_tensor(pitches, dtype=torch.float32, device=device), indexing="ij"))
    ahead = -torch.stack([pitch.cos() * yaw.cos(), pitch.cos() * yaw.sin(), pitch.sin()], 1)
    right = torch.stack([-yaw.sin(), yaw.cos(), torch.zeros_like(yaw)], 1)
    return torch.stack([right, torch.linalg.cross(ahead, right), ahead], 1)


class Pose:
    """Finds from where the photo saw the object. The photo's part around the subject is compared with drawings of the
    object: first from everywhere, small; then the best ones are improved, larger every time."""

    def __init__(self, s, rgb, mask, K, torch):
        """s: the splats in their cube; rgb (H,W,3), mask (H,W) uint8; K (3,3) of the photo, pixels."""
        import numpy as np

        self.s, self.torch, self.device = s, torch, s["means"].device
        rows, cols = (np.flatnonzero((mask > 127).any(i)) for i in (1, 0))
        self.box = float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)       # left, top, right, bottom
        side = 1.24 * max(self.box[2] - self.box[0], self.box[3] - self.box[1])
        x0, y0 = (self.box[0] + self.box[2] - side) / 2, (self.box[1] + self.box[3] - side) / 2
        self.square, self.K = (x0, y0, side), K
        # the square may leave the photo: nothing is known there
        t = torch.from_numpy(np.dstack([rgb * (mask[..., None] / 255.0), mask, np.full(mask.shape, 255.0)]).astype(np.float32)).to(self.device)
        self.whole = t.permute(2, 0, 1)[None] / 255
        self.few = s if len(s["means"]) <= 40_000 else self.some(40_000)

    def some(self, count):
        """Fewer and larger splats, for small drawings."""
        n = len(self.s["means"])
        pick = self.torch.randperm(n, device=self.device)[:count]
        return dict({k: v[pick] for k, v in self.s.items()}, scales=self.s["scales"][pick] * math.sqrt(n / count))

    def target(self, size):
        """The square around the subject at size x size: (colours over black (3), outline, known), and its K."""
        torch = self.torch
        F, (x0, y0, side) = torch.nn.functional, self.square
        shrink = max(1, int(side / size))                                                  # averages, so that nothing aliases
        whole = F.avg_pool2d(self.whole, shrink, ceil_mode=True, count_include_pad=False) if shrink > 1 else self.whole
        at = (torch.arange(size, device=self.device) + 0.5) / size * side
        h, w = whole.shape[-2:]
        gx, gy = (x0 + at) / (w * shrink) * 2 - 1, (y0 + at) / (h * shrink) * 2 - 1
        grid = torch.stack(torch.meshgrid(gx, gy, indexing="xy"), -1)[None]
        got = F.grid_sample(whole, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0].permute(1, 2, 0)
        k = size / side
        return got, torch.tensor([[self.K[0][0] * k, 0, (self.K[0][2] - x0) * k], [0, self.K[1][1] * k, (self.K[1][2] - y0) * k],
                                  [0, 0, 1]], dtype=torch.float32, device=self.device)

    def distance(self, R):
        """Where the object must be, turned by R (n,3,3), to fill the subject's box in the photo → (n,3)."""
        torch = self.torch
        K, (left, top, right, bottom) = self.K, self.box
        solid = self.few["opacity"] > 0.3
        x = self.few["means"][solid if solid.sum() > 100 else slice(None)][:20_000] @ R.mT                   # (n,N,3)
        want_c = torch.tensor([(left + right) / 2, (top + bottom) / 2], device=self.device)
        want_s = torch.tensor([right - left, bottom - top], device=self.device)
        c = torch.tensor([K[0][2], K[1][2]], device=self.device, dtype=torch.float32)
        f = torch.tensor([K[0][0], K[1][1]], device=self.device, dtype=torch.float32)
        t = torch.stack([torch.zeros(len(R)), torch.zeros(len(R)), torch.full((len(R),), float(f[0] / want_s.max()))], 1).to(self.device)
        for _ in range(6):
            p = x + t[:, None]
            uv = p[..., :2] / p[..., 2:].clamp(min=0.05) * f + c
            lo, hi = (torch.quantile(uv, q, dim=1) for q in (0.003, 0.997))
            grow = ((hi - lo) / want_s).amax(1)
            z = (t[:, 2] * grow).clamp(min=0.6)
            t = torch.cat([t[:, :2] * (z / t[:, 2])[:, None] + (want_c - (lo + hi) / 2) / f * z[:, None], z[:, None]], 1)
        return t

    def draw(self, s, R, t, K, size):
        import gs_render

        w2c = self.torch.cat([self.torch.cat([R, t[:, None]], 1), R.new_tensor([[0, 0, 0, 1]])])
        return gs_render.draw(s["means"], s["quats"], s["scales"], s["opacity"], s["colors"], K, w2c, size, size, exact=True)

    def error(self, drawing, target):
        """How different a drawing is from the photo, per pixel of the subject. The outline and the colours count alike."""
        rgb, cover, _ = drawing
        known = target[..., 4]
        area = (target[..., 3] * known).sum().clamp(min=1)
        return (((cover - target[..., 3]).abs() + (rgb - target[..., :3]).abs().mean(-1) * 2) * known).sum() / area

    def improve(self, R, t, size, steps, s):
        """Turns and moves the object a little until it fits better → R, t, error."""
        import body_motion as bm
        from gs_render import rotation

        torch = self.torch
        target, K = self.target(size)
        turn, move = (torch.zeros(3, device=self.device, requires_grad=True) for _ in range(2))
        opt = torch.optim.Adam([{"params": [turn], "lr": 0.02}, {"params": [move], "lr": 0.01}])
        best = None

        def now():
            z = t[2] * move[2].exp()
            return rotation(bm.small_turn(turn[None]))[0] @ R, torch.stack([t[0] / t[2] * z + move[0] * t[2] / 2, t[1] / t[2] * z + move[1] * t[2] / 2, z])

        stuck = 0
        for i in range(steps):
            R1, t1 = now()
            e = self.error(self.draw(s, R1, t1, K, size), target)
            if best is None or float(e.detach()) < 0.998 * best[2]:
                best, stuck = (R1.detach(), t1.detach(), float(e.detach())), 0
            else:
                stuck += 1
            if stuck == 6:                                          # smaller steps, and when they do not help either, enough
                if opt.param_groups[0]["lr"] < 0.003:
                    break
                stuck = 0
                for g in opt.param_groups:
                    g["lr"] *= 0.3
            opt.zero_grad()
            e.backward()
            opt.step()
        return best

    def roughly(self, guess=None):
        """→ R (3,3), t (3,), how different it still is. guess: (yaw, pitch) in degrees, a place that is worth a try too."""
        torch = self.torch
        R = looking(range(0, 360, 15), (-15, 0, 15, 30, 50, 75), self.device, torch)
        if guess:
            R = torch.cat([looking(*([v] for v in guess), self.device, torch), R])
        t = torch.cat([self.distance(r) for r in R.split(8)])
        target, K = self.target(64)
        few = self.few if len(self.few["means"]) <= 12_000 else self.some(12_000)
        with torch.no_grad():
            e = torch.stack([self.error(self.draw(few, r, p, K, 64), target) for r, p in zip(R, t)])
        # the guess, and the best of the whole circle, but not neighbours of each other
        order, picked = e.argsort().tolist(), [0] if guess else []
        for i in order:
            if len(picked) < 6 and all(float((R[i].mT @ R[j]).diagonal().sum()) < 1 + 2 * math.cos(math.radians(25)) for j in picked):
                picked.append(i)
        tries = sorted((self.improve(R[i], t[i], 96, 40, few) for i in picked), key=lambda b: b[2])
        return min((self.improve(*b[:2], 192, 60, self.few) for b in tries[:2]), key=lambda b: b[2])

    def exactly(self, R, t):
        """→ R, t: the object in the frame of the photo's camera, still in its own size; how well it fits; the last drawing."""
        torch, size, found = self.torch, int(min(512, max(96, self.square[2]))), None
        while found is None:
            try:
                found = self.improve(R, t, size, 60, self.s)
            except torch.cuda.OutOfMemoryError:
                if size <= 192:
                    raise
            if found is None:                                       # outside the handler, which holds on to the memory
                free(torch)
                size = max(192, round(size * 0.75))
        (R1, t1, _), (target, K) = found, self.target(size)
        with torch.no_grad():
            rgb, cover, depth = self.draw(self.s, R1, t1, K, size)
        a, b = cover > 0.5, target[..., 3] > 0.5
        both = a & b
        ahead = -R1[2]                                              # from the object to the camera, in its cube
        note = {"overlap": round(float(both.sum() / ((a | b) & (target[..., 4] > 0.5)).sum().clamp(min=1)), 3),
                "db": round(-10 * math.log10(max(1e-9, float(((rgb - target[..., :3])[both] ** 2).mean()))), 2) if both.any() else 0.0,
                "yaw": round(math.degrees(math.atan2(float(ahead[1]), float(ahead[0]))), 1), "pitch": round(math.degrees(math.asin(float(ahead[2].clamp(-1, 1)))), 1)}
        return R1, t1, note, (depth / cover.clamp(min=1e-3), cover, target, K, size)


def real_size(seen, square, distance, torch):
    """How many metres the object's unit is: what MoGe-3 measured in the photo (h,w; NaN unknown) over what is drawn."""
    depth, cover, target, _, size = seen
    F, (x0, y0, side), (H, W) = torch.nn.functional, square, distance.shape
    at = (torch.arange(size, device=depth.device) + 0.5) / size * side
    grid = torch.stack(torch.meshgrid((x0 + at) / W * 2 - 1, (y0 + at) / H * 2 - 1, indexing="xy"), -1)[None]
    real = F.grid_sample(distance[None, None], grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
    ok = (cover > 0.9) & (target[..., 3] > 0.95) & torch.isfinite(real) & (real > 0)
    return float((real[ok] / depth[ok]).median()) if ok.sum() > 50 else None


def move(s, R, t, scale, torch):
    """The splats in the frame of the photo's camera, in metres."""
    import body_motion as bm

    q = s["quats"].new_tensor(bm.quaternion(R[None].double().cpu().numpy()))
    return dict(s, means=(s["means"] @ R.T + t) * scale, scales=s["scales"] * scale, quats=bm.after(q.expand(len(s["quats"]), 4), s["quats"]))


def shown(s, light, K, height, width, torch, most=1024):
    """Which splats of s the photo's camera sees. light: the same object, with fewer splats if s has many: it is what is drawn."""
    import gs_render

    k = min(1.0, most / max(height, width))
    h, w = round(height * k), round(width * k)
    Ks = torch.tensor([[K[0][0] * k, 0, K[0][2] * k], [0, K[1][1] * k, K[1][2] * k], [0, 0, 1]], dtype=torch.float32, device=s["means"].device)
    with torch.no_grad():
        _, cover, depth = gs_render.draw(*(light[k] for k in ("means", "quats", "scales", "opacity", "colors")), Ks,
                                         torch.eye(4, device=Ks.device), h, w)
        x, y, z = s["means"].unbind(1)
        u, v = ((p / z.clamp(min=1e-6) * Ks[i, i] + Ks[i, 2]).floor().long() for i, p in enumerate((x, y)))
        at = v.clamp(0, h - 1) * w + u.clamp(0, w - 1)
        near = (depth / cover.clamp(min=1e-3)).view(-1)[at]
        thick = 0.02 * (s["means"].amax(0) - s["means"].amin(0)).norm()
        return (u >= 0) & (u < w) & (v >= 0) & (v < h) & (cover.view(-1)[at] > 0.3) & (z < near + thick)


def sheet(path, s, torch, size=400):
    """around.jpg: the object from eight sides, seen from its cube."""
    import gs_render

    look = looking(range(0, 360, 45), (15,), s["means"].device, torch)
    K = torch.tensor([[2.2 * size, 0, size / 2], [0, 2.2 * size, size / 2], [0, 0, 1]], device=s["means"].device)
    tiles = []
    for R in look:
        w2c = torch.eye(4, device=R.device)
        w2c[:3, :3], w2c[2, 3] = R, 2.6
        with torch.no_grad():
            rgb, cover, _ = gs_render.draw(s["means"], s["quats"], s["scales"], s["opacity"], s["colors"], K, w2c, size, size)
        tiles.append((rgb + (1 - cover[..., None]) * 0.94).clamp(0, 1))
    grid = torch.cat([torch.cat(tiles[:4], 1), torch.cat(tiles[4:], 1)])
    save_jpg(path, (grid * 255).round().byte().cpu().numpy(), 92)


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
    import cv2
    import front_worker as fw
    import gs_render
    import numpy as np
    import splat_io

    gs_render.ENGINE = "torch"                                      # this runtime has no compiled gsplat
    out = req["output_dir"]
    os.makedirs(out, exist_ok=True)
    photo = read_picture(req["image"])
    H, W = photo.shape[:2]
    img, small = fit_side(photo, 2560), fit_side(photo, int(req.get("moge_max_side", 1536)))
    h, w = img.shape[:2]

    distance, fov, _, _ = fw.scene_depth(dict(req, passes=1), small, device, torch)
    free(torch)
    progress(0.2, "cutting the object out")
    mask, colours = cut_out(img, req["birefnet_path"], device, torch)
    free(torch)
    save_png(os.path.join(out, "mask.png"), mask)
    touches = [n for n, line in (("left", mask[:, 0]), ("right", mask[:, -1]), ("top", mask[0]), ("bottom", mask[-1])) if (line > 127).mean() > 0.03]
    if touches:
        log(f"the object is cut by the edge of the photo ({', '.join(touches)}): the part outside is imagined too")
    rows, cols = np.flatnonzero((mask > 0).any(1)), np.flatnonzero((mask > 0).any(0))
    edge = round(0.05 * max(len(rows), len(cols)))
    part = np.s_[max(0, rows[0] - edge):rows[-1] + 1 + edge, max(0, cols[0] - edge):cols[-1] + 1 + edge]
    f = w / 2 / math.tan(math.radians(fov) / 2)
    K = [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]

    def judge(light, camera):
        pose = Pose(light, colours, mask, K, torch)
        R, t, e = pose.roughly((camera["yaw"], camera["pitch"]))
        return e, pose, R, t

    s, (pose, R, t), tried = imagine(req, np.dstack([colours, mask])[part], judge, device, torch)
    free(torch)
    progress(0.92, "finding where the photo was taken from")
    sheet(os.path.join(out, "around.jpg"), pose.s, torch)
    R, t, note, seen = pose.exactly(R, t)
    metres = torch.from_numpy(cv2.resize(np.where(distance > 0, distance, np.nan).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)).to(device)
    scale = real_size(seen, pose.square, metres, torch)
    note.update(tried, scale=scale, fov_x=round(fov, 2), cut_by=touches)
    if scale is None:
        log("the size of the object could not be measured; it is put one metre away")
        scale = 1 / float(t[2])
    s, light = (move(x, R, t, scale, torch) for x in (s, pose.s))
    ends = light["means"].quantile(torch.tensor([0.01, 0.99], device=device), dim=0)
    note.update(up=[round(float(v), 5) for v in R[:, 2]], centre=[round(float(v), 4) for v in ends.mean(0)])       # its own vertical is z
    log(f"the object covers the photo's subject by {note['overlap']:.0%} seen from {note['yaw']}° and {note['pitch']}° above; "
        f"its colours match at {note['db']} dB; it is {float(t[2]) * scale:.2f} m away")
    if note["overlap"] < 0.75:
        log("the imagined object does not match the photo's outline well: its place in the scene is approximate")
    visible = shown(s, light, K, h, w, torch)
    s["provenance"] = torch.where(visible, splat_io.INFERRED, splat_io.GENERATIVE)
    k = W / w
    camera = {"width": W, "height": H, "fx": f * k, "fy": f * k, "cx": W / 2, "cy": H / 2}
    path = os.path.join(out, "object.npz")
    n = splat_io.save(path, s, camera, note)
    progress(1.0, "done")
    emit("result", outputs={"splats": path, "mask": os.path.join(out, "mask.png"), "around": os.path.join(out, "around.jpg")}, camera=camera,
         count=n, report=note, vram_peak_mib=vram_peak_mib(torch))


if __name__ == "__main__":
    run(main)
