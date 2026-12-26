"""Front engine (2D2VR 3.0): a photo or a video as splats seen from the front - runtime 'photo-cu128'.

What the camera saw becomes splats with real relief; nothing is invented except a narrow strip of background right
behind each silhouette, so moving the head does not open black gaps. For every picture:
  1. MoGe-3 measures it in metres with its lens (EXIF, checked); several passes for photos.
  2. Sapiens2 gives each person their own shape (noses, chins, folds), at the distance the scene puts them.
  3. InfiniDepth, asked at about 1500 measured points, draws the relief and the edges at any density
     (infinisplat_net.py); its overall shape is held to the measurement (front_geometry.Anchor).
  4. Edges go to one side or the other, and the background goes on behind the silhouettes (hidden_band).
  5. InfiniSplat's implicit head turns points of the picture into Gaussians. A photo chooses its points by detail and
     real area; a video asks for the same points in every frame, which is what a splat video needs.
A video adds: one lens and one size of the world for the clip, a depth that does not breathe (Stabiliser), still parts
that stay put (Hold), and frames written as they are done (an interrupted run resumes).

Request, both: {"mode": "photo" | "video", "output_dir", "moge_path", "infinisplat_path", "human_seg" | null,
  "human_pointmap" | null, "fov_x": null | degrees, "grid": points of the depth grid, "move": 0.2 (metres the head may
  move sideways), "moge_max_side": 1536, "refine_steps": 3, "without": null | {...} (without.py: the scene without a
  subject that another engine rebuilds; "fov_x" is then the lens to use, no questions asked), "allow_cpu": false}
  photo: {"image", "passes": 1 | 2 | 3, "budget": splats, "colour_side": 2560}
  video: {"frames": [...], "keyframe_interval": 30, "hidden_step": 3, "moge_level": 9}
Result: photo {"outputs": {"splats": front.npz, "relief": relief.png}, "camera", "count", "report"};
        video {"outputs": {"frames_dir", "meta", "relief"}, "frames", "count", "camera", "quant", "scale", ...}
  With "without" also outputs.original (original.npz: "frames", "depth" (n,h,w) in the metres of these splats, NaN unknown):
  how far everything is in the picture as it was, the subject included, so that join_worker.py can put the subject back.
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _protocol import cap_vram, emit, log, progress, run, torch_env, vram_peak_mib  # noqa: E402
from pictures import fit_side, read_picture  # noqa: E402


# ------------------------------------------------------------------------------------------------- the pictures

def grid_size(h, w, points):
    """Rows and columns of about ``points`` square cells with the picture's shape (even numbers)."""
    r = math.sqrt(points / (h * w))
    return max(16, 2 * round(h * r / 2)), max(16, 2 * round(w * r / 2))


def to_tensor(img, device, torch):
    return torch.from_numpy(img.copy()).to(device).permute(2, 0, 1).float() / 255


def resized(t, size, torch):
    """(3,H,W) at another size, without aliasing."""
    if tuple(t.shape[-2:]) == tuple(size):
        return t
    return torch.nn.functional.interpolate(t[None], size=tuple(size), mode="bilinear", align_corners=False,
                                           antialias=True)[0].clamp(0, 1)


def network_input(t, torch):
    """The picture as InfiniSplat takes it: 1152 x 1536 (upright pictures: 1536 x 1152)."""
    from infinisplat_net import NET_H, NET_W

    return resized(t, (NET_H, NET_W) if t.shape[1] <= t.shape[2] else (NET_W, NET_H), torch)[None]


def shade(logd, f_px, torch):
    """Grey relief of a log depth map (H,W tensor), lit from the upper left -> (H,W) uint8 array."""
    z = torch.exp(torch.nan_to_num(logd))
    gx, gy = torch.zeros_like(z), torch.zeros_like(z)
    gx[:, 1:-1], gy[1:-1] = (z[:, 2:] - z[:, :-2]) / 2, (z[2:] - z[:-2]) / 2
    n = torch.stack([-gx * f_px / z, -gy * f_px / z, torch.ones_like(z)], -1)
    n = n / n.norm(dim=-1, keepdim=True)
    v = (n @ torch.nn.functional.normalize(n.new_tensor([-0.4, -0.5, 0.77]), dim=0)).clamp(0, 1)
    return torch.where(torch.isfinite(logd), 40 + 215 * v, torch.zeros_like(v)).byte().cpu().numpy()


def relief_sheet(path, img, maps, f_px, box, torch, side=900):
    """relief.png: the picture | the measured relief | the relief used (the people, or the whole picture)."""
    import numpy as np
    from PIL import Image

    y0, y1, x0, x1 = box or (0, img.shape[0], 0, img.shape[1])
    panels = [img[y0:y1, x0:x1]] + [np.repeat(shade(m, f_px, torch)[y0:y1, x0:x1, None], 3, 2) for m in maps]
    Image.fromarray(fit_side(np.concatenate(panels, 1), side * len(panels))).save(path)


# -------------------------------------------------------------------------------------------- the measured depth

def load_moge(path, device):
    os.environ.setdefault("FLEX_GEMM_AUTOTUNE_MODE", "never")
    import flex_gemm

    flex_gemm.config.AUTOTUNE_MODE = "never"          # no slow autotuning on the first call
    from moge.model.v3 import MoGeModel

    return MoGeModel.from_pretrained(path).to(device).eval()


def load_network(path, device):
    import infinisplat_net

    return infinisplat_net.load(path, device)


class People:
    """The people of a picture with their own 3D shape (Sapiens2). Without its models: nobody."""

    def __init__(self, seg_path, pointmap_path, device, torch, several=True):
        self.device, self.torch, self.several = device, torch, several
        self.seg = self.pm = None
        self.box = None                                  # a video keeps the same crop while it fits
        if not (seg_path and pointmap_path):
            return
        import human_geometry as hg

        try:
            self.seg, _ = hg.load(seg_path, "seg", device, torch)
            self.pm, _ = hg.load(pointmap_path, "pointmap", device, torch)
        except Exception as e:  # noqa: BLE001 - an improvement, not a requirement
            self.seg = self.pm = None
            log(f"the people's own shape is not available ({type(e).__name__}: {str(e)[:200]}); the scene's depth "
                "is used for them")
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def _parts(self, mask):
        """Separate people (or groups that touch), the largest first."""
        import numpy as np

        if not self.several:
            return [mask]
        import cv2

        m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        big = sorted((k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] > max(400, 0.002 * mask.size)),
                     key=lambda k: -st[k, cv2.CC_STAT_AREA])[:4]
        return [mask & (lab == k) for k in big]

    def _box(self, mask):
        """The crop around the people, with a margin. A video keeps its crop while the people are well inside it and
        fill it: the same person seen through the same crop has the same shape in every frame."""
        import human_geometry as hg
        import numpy as np

        box = hg.crop_box(mask)
        if box is None or self.several:
            return box
        old = self.box
        if old is not None:
            rows, cols = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
            spare = 0.03 * max(old[1] - old[0], old[3] - old[2])
            size = lambda b: (b[1] - b[0]) * (b[3] - b[2])              # noqa: E731
            h, w = mask.shape
            if (rows[0] - old[0] >= min(spare, rows[0]) and old[1] - rows[-1] >= min(spare, h - 1 - rows[-1])
                    and cols[0] - old[2] >= min(spare, cols[0]) and old[3] - cols[-1] >= min(spare, w - 1 - cols[-1])
                    and size(box) > 0.6 * size(old)):
                return old
        self.box = box
        return box

    def shape(self, img, depth, f_px):
        """The people's shape put into the depth (metres, NaN = unknown) at the distance the scene gives them.
        -> (depth, {"count", "scale": their real size over the scene's, "lens_px": Sapiens2's own lens, "box"},
        weight map: 1 well inside the people, 0 outside)."""
        import human_geometry as hg
        import numpy as np

        info, weight = {"count": 0, "scale": None, "lens_px": None, "box": None}, np.zeros(depth.shape, np.float32)
        if self.seg is None:
            return depth, info, weight
        ramp = max(3, round(6 * max(depth.shape) / 1536))
        ratios, lenses, sizes, boxes = [], [], [], []
        for part in self._parts(hg.people_mask(self.seg, img, self.torch, self.device)):
            box = self._box(part)
            if box is None:
                continue
            crop, own_f = hg.pointmap_depth(self.pm, img, box, f_px, self.torch, self.device)
            y0, y1, x0, x1 = box
            human = np.full(depth.shape, np.nan)
            human[y0:y1, x0:x1] = crop
            human[~part] = np.nan
            valid = np.isfinite(depth) & (depth > 0)
            fused, ratio = hg.fuse_people(np.where(valid, depth, np.nan), valid, human, part, ramp)
            if ratio is None:
                continue
            both = valid & part & np.isfinite(human) & (human > 0)
            depth = np.where(valid, fused, np.nan)
            weight = np.maximum(weight, hg.inner_weight(both, ramp))
            ratios.append(1 / ratio)
            lenses.append(own_f)
            sizes.append(int(part.sum()))
            boxes.append(box)
        if ratios:
            info = {"count": len(ratios), "scale": float(np.average(ratios, weights=sizes)),
                    "lens_px": float(np.average(lenses, weights=sizes)),
                    "box": [min(b[0] for b in boxes), max(b[1] for b in boxes), min(b[2] for b in boxes),
                            max(b[3] for b in boxes)]}
        return depth, info, weight


def world_scale(scales):
    """The factor that makes people as big as they are in reality, from Sapiens2 (bounded); 1 without people."""
    import numpy as np

    s = [x for x in scales if x]
    return float(np.clip(np.median(s), 0.5, 2.0)) if s else 1.0


# ---------------------------------------------------------------------------------------- from depth to surfaces

class Surface:
    """A picture's surfaces, ready for the splats: the depth network anchored to the measured depth, with clean
    edges and the background carried on behind the silhouettes."""

    def __init__(self, net, picture, measured, people, f_px, size, torch, move, sky=None, hold=None):
        """picture (3,H,W) in [0,1]; measured (h,w) log depth, NaN unknown; people (h,w) in [0,1]; f_px: the lens in
        pixels of ``measured``; size: the rows and columns of the grid to work on; sky: log depth of the backdrop."""
        import front_geometry as fg
        import infinisplat_net as isn

        self.size, dev = size, picture.device
        gh, gw = size
        self.f = f_px * gw / measured.shape[1]
        self.image = resized(picture, size, torch)
        self.x = network_input(picture, torch)
        fine_edges = fg.dilate(fg.steps(measured, 0.04), 2)
        share = float((people > 0.5).float().mean())
        weight = 1 + (people > 0.5) * min(7.0, max(0.0, 0.8 * (1 - share) / max(share, 1e-3) - 1))
        ok = torch.isfinite(measured) & ~fine_edges
        if int(ok.sum()) < 50:
            ok = torch.isfinite(measured)
        xy, d = isn.prompts(torch.exp(torch.nan_to_num(measured)), ok, weight=weight)
        with torch.no_grad():
            feats = net.depth.encode(self.x, xy, d)

            def ask(s):
                return net.depth.query(feats, isn.pixel_grid(*s, dev)).log().reshape(s)

            fine = ask(size)
            # the measured map is compared on a grid no finer than itself
            low = size if gh * gw <= 1.3 * measured.numel() else tuple(measured.shape)
            ref = fg.resize_log(measured, low)
            ppl = resized(people[None], low, torch)[0] if float(people.max()) > 0 else None
            unit = max(low) / 1536
            anchor = fg.Anchor(fine if low == size else ask(low), ref, ppl, cell=max(4.0, 16 * unit),
                               people_cell=max(2.0, 4 * unit))
        self.report = anchor.report
        depth = anchor.map(fine)
        unknown = ~torch.isfinite(fg.resize_log(measured, size))
        depth, self.backdrop = fg.fill_far(torch.where(unknown, torch.full_like(depth, fg.NAN), depth), depth, sky)
        if hold is not None:
            depth = hold(depth, self.image)
        px = max(gh, gw) / 1536
        self.depth, self.edges = fg.sharpen_edges(depth, self.image, radius=max(1, round(3 * px)))
        self.measured = ref
        self.band = fg.hidden_band(self.depth, self.image, self.f, move=move, max_px=max(8, round(96 * px)),
                                   rim=max(1, round(2 * px)))


# ------------------------------------------------------------------------------------------------------ a photo

def times_as_far(a, b, use):
    """Median of depth a over depth b (h,w arrays, NaN unknown) where ``use``; 1 when there is too little to compare."""
    import numpy as np

    ok = use & np.isfinite(a) & np.isfinite(b) & (np.nan_to_num(b) > 0)
    return float(np.median(a[ok] / b[ok])) if ok.sum() > 200 else 1.0


def scene_depth(req, img, device, torch, original=None):
    """MoGe-3 on the photo, its mirror image and at a coarser level: the median depth (metres, NaN = unknown), the
    field of view used, the model's own guess of it and how much the passes differ. ``original``: the photo before
    something was taken out of it and where that was; a fifth value is then its depth, in the size of the scene's."""
    import numpy as np

    import metric_depth as md

    exif, steps, n = req.get("fov_x"), int(req.get("refine_steps", 3)), max(1, int(req.get("passes", 3)))
    progress(0.02, "loading the depth model")
    moge = load_moge(req["moge_path"], device)

    def look(fov, level, flip):
        d, _, _, K = md.moge_pass(moge, img, fov, level, flip, steps, device, torch)
        return d, md.fov_of(K, img.shape[1])

    progress(0.12, "measuring the photo")
    first, guess = look(None, 9, False)
    fov, depths = exif or guess, []
    for k, (level, flip) in enumerate([(9, False), (9, True), (7, False)][:n]):
        progress(0.14 + 0.03 * k, f"measuring the photo ({k + 1} of {n})")
        depths.append(first if k == 0 and not exif else look(fov, level, flip)[0])
    depth, spread = md.combine_passes(depths)
    out = depth, fov, guess, round(float(np.nanmedian(spread)), 5) if n > 1 else None
    if original is None:
        return out
    was = md.moge_pass(moge, original[0], fov, 9, False, steps, device, torch)[0]
    return *out, was * times_as_far(depth, was, ~original[1])


def measure_photo(req, img, device, torch, original=None):
    """The photo's depth in metres with the people's shape in it.
    -> (depth (h,w), the scene's alone, the people's weight, the lens in pixels, report, the original picture's depth)."""
    import metric_depth as md

    w, exif, rep = img.shape[1], req.get("fov_x"), {}
    scene, fov, guess, rep["spread"], *was = scene_depth(req, img, device, torch, original)
    guess = {"MoGe": guess}
    if device.type == "cuda":
        torch.cuda.empty_cache()
    f_px = w / 2 / math.tan(math.radians(fov) / 2)
    progress(0.24, "the people's own shape")
    ppl = People(req.get("human_seg"), req.get("human_pointmap"), device, torch)
    depth, info, weight = ppl.shape(img, scene, f_px)
    del ppl
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if info["lens_px"]:
        guess["Sapiens2"] = math.degrees(2 * math.atan(w / 2 / info["lens_px"]))
    used, src, note = md.lens_choice(exif, guess) if original is None else (fov, "given", f"{fov:.1f}°, as given")
    if exif and used and src.startswith("models"):
        # both models say the photo was zoomed or cropped: depths scale with the lens, the picture stays the same
        k = math.tan(math.radians(fov) / 2) / math.tan(math.radians(used) / 2)
        depth, scene, f_px, fov = depth * k, scene * k, f_px * k, used
    rep["lens"] = {"exif_deg": exif, "models_deg": {k: round(v, 2) for k, v in guess.items()},
                   "used_deg": round(fov, 2), "note": note}
    log("the photo's lens: " + note)
    scale = world_scale([info["scale"]])
    if info["count"]:
        log(f"{info['count']} person(s) with their own shape; the world's size ×{scale:.3f} to match them")
    rep.update(people=info["count"], scale=round(scale, 4), scale_from="the people" if info["count"] else "MoGe-3",
               people_box=info["box"])
    return depth * scale, scene * scale, weight, f_px, rep, was[0] * scale if was else None


def photo(req, device, torch):
    import numpy as np

    import front_geometry as fg
    import infinisplat_net as isn
    import splat_io

    out = req["output_dir"]
    os.makedirs(out, exist_ok=True)
    full = read_picture(req["image"])
    H, W = full.shape[:2]
    side, original, filled = int(req.get("moge_max_side", 1536)), None, None
    if req.get("without"):
        from without import Without

        before = fit_side(full, side)
        full, filled = Without(req["without"], log).picture(0, full)
        original = before, resized(torch.from_numpy(filled)[None].float(), before.shape[:2], torch)[0].numpy() > 0.01
    img = fit_side(full, side)
    depth, scene, weight, f_px, rep, was = measure_photo(req, img, device, torch, original)
    T = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(device)              # noqa: E731
    logs = lambda a: torch.log(torch.where(T(a) > 0, T(a), torch.full_like(T(a), fg.NAN)))      # noqa: E731

    progress(0.42, "loading the splat model")
    net = load_network(req["infinisplat_path"], device)
    progress(0.55, "relief and edges")
    size = grid_size(H, W, int(req.get("grid", isn.NET_H * isn.NET_W)))
    big = to_tensor(fit_side(full, max(int(req.get("colour_side", 2560)), max(size))), device, torch)
    s = Surface(net, big, logs(depth), T(weight), f_px, size, torch, float(req.get("move", 0.2)))
    gh, gw = size
    box = [round(v * gw / img.shape[1]) for v in rep["people_box"]] if rep["people_box"] else None
    relief_sheet(os.path.join(out, "relief.png"), (s.image * 255).byte().permute(1, 2, 0).cpu().numpy(),
                 [fg.resize_log(logs(scene), size), s.depth], s.f, box, torch)

    progress(0.65, "making the splats")
    z = torch.exp(s.depth)
    yx, area, kind, d = isn.surface_samples(z, s.image, s.f, s.f, gw / 2, gh / 2, int(req.get("budget", 1_500_000)))
    with torch.no_grad():
        raw = net.head.query(net.image.encode(s.x), yx)
        del net
        near = isn.nearest(d)
        colour = fg.sample(big, yx)
        m, cov, col, op = isn.compose(raw, yx, d, colour, s.f, s.f, size, area, kind, near)
        del raw
        scales, quats = isn.cov_to_scale_quat(cov)
        del cov
    ld, rgb, a = s.band
    op = fg.solid_in_front(op, fg.sample(a[None], yx)[:, 0])
    keep = op > 0.01
    seen = {"means": m[keep], "scales": scales[keep], "quats": quats[keep], "colors": col[keep], "opacity": op[keep]}
    seen["provenance"] = torch.full((int(keep.sum()),), splat_io.INFERRED, device=device)
    if filled is not None:
        there = fg.sample(torch.from_numpy(filled)[None].float().to(device), yx)[keep, 0] > 0.5
        seen["provenance"][there] = splat_io.UNKNOWN
    band = fg.patches(torch.log(isn.placed(torch.exp(ld), near)), rgb, a, s.f, s.f, max(1, round(gw / 1536)))
    band["provenance"] = torch.full((len(band["means"]),), splat_io.UNKNOWN, device=device)
    splats = splat_io.join(seen, band)
    cam = {"width": W, "height": H, "fx": f_px * W / img.shape[1], "fy": f_px * W / img.shape[1], "cx": W / 2,
           "cy": H / 2}
    rep.update(grid=list(size), splats=int(keep.sum()), hidden=len(band["means"]), edges=round(s.edges, 4),
               anchor=s.report, backdrop=round(float(s.backdrop.float().mean()), 4))
    path = os.path.join(out, "front.npz")
    n = splat_io.save(path, splats, cam, rep)
    log(f"{n:,} splats: {rep['splats']:,} on what the photo shows, {rep['hidden']:,} right behind its silhouettes")
    outputs = {"splats": path, "relief": os.path.join(out, "relief.png")}
    if was is not None:
        outputs["original"] = os.path.join(out, "original.npz")
        np.savez(outputs["original"], frames=[0], depth=was[None].astype(np.float32))
    progress(1.0, "done")
    emit("result", outputs=outputs, camera=cam, count=n, report=rep, vram_peak_mib=vram_peak_mib(torch))


# ------------------------------------------------------------------------------------------------------ a video

class FrameWriter:
    """Compresses and writes frames in the background (zlib works outside Python's lock), a few at a time."""

    def __init__(self, folder, quant, threads=3, waiting=4):
        from concurrent.futures import ThreadPoolExecutor

        import splv_codec

        self.codec, self.folder, self.quant = splv_codec, folder, quant
        self.pool, self.waiting, self.jobs = ThreadPoolExecutor(threads), waiting, []
        self.prev = None

    def _write(self, i, arr, prev, note):
        data = self.codec.encode_frame(arr, prev)
        path = os.path.join(self.folder, f"{i:06d}.bin")
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.replace(path + ".tmp", path)
        with open(path + ".json", "w") as f:             # its note says that the frame is complete
            json.dump(dict(note, key=prev is None, bytes=len(data)), f)

    def add(self, i, splats, key, note):
        self.put(i, self.codec.quantize(*splats, self.quant), key, note)

    def put(self, i, arr, key, note):
        key = key or self.prev is None
        self.jobs.append(self.pool.submit(self._write, i, arr, None if key else self.prev, note))
        self.prev = arr
        while len(self.jobs) > self.waiting:
            self.jobs.pop(0).result()

    def close(self):
        for j in self.jobs:
            j.result()
        self.jobs = []
        self.pool.shutdown()


def first_missing(folder, n, keep=True):
    """The first frame still to be made; whatever comes after it is deleted (it was stored relative to it), or everything
    when nothing of what is there can be kept."""
    done = lambda i: all(os.path.exists(os.path.join(folder, f"{i:06d}.bin{e}")) for e in ("", ".json"))  # noqa: E731
    k = next((i for i in range(n) if not done(i)), n) if keep else 0
    for i in range(k, n):
        for e in ("", ".json", ".tmp"):
            p = os.path.join(folder, f"{i:06d}.bin{e}")
            if os.path.exists(p):
                os.remove(p)
    return k


def video(req, device, torch):
    import numpy as np

    import front_geometry as fg
    import infinisplat_net as isn
    import metric_depth as md
    import splv_codec as codec

    frames, out = req["frames"], req["output_dir"]
    fdir = os.path.join(out, "frames")
    os.makedirs(fdir, exist_ok=True)
    meta_path = os.path.join(out, "video_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    side, level, steps = int(req.get("moge_max_side", 1024)), int(req.get("moge_level", 9)), int(req.get("refine_steps", 2))
    move, every = float(req.get("move", 0.2)), int(req.get("keyframe_interval", 30))

    progress(0.0, "loading the models")
    moge = load_moge(req["moge_path"], device)
    ppl = People(req.get("human_seg"), req.get("human_pointmap"), device, torch, several=False)
    net = load_network(req["infinisplat_path"], device)
    T = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(device)              # noqa: E731
    logs = lambda a: torch.log(torch.where(T(a) > 0, T(a), torch.full_like(T(a), fg.NAN)))      # noqa: E731

    def measure(img, fov):
        """-> (depth with the people's shape, notes about them, their weight, field of view in degrees)."""
        depth, _, _, K = md.moge_pass(moge, img, fov, level, False, steps, device, torch)
        f = img.shape[1] / 2 / math.tan(math.radians(fov or md.fov_of(K, img.shape[1])) / 2)
        depth, info, weight = ppl.shape(img, depth, f)
        return depth, info, weight, fov or md.fov_of(K, img.shape[1])

    H, W = read_picture(frames[0]).shape[:2]
    size = grid_size(H, W, int(req.get("grid", 450_000)))
    begins = [0, *(c for c in sorted(req.get("cuts") or []) if 0 < c < len(frames))]     # the first frame of every shot
    without = None
    if req.get("without"):
        from without import Without

        without = Without(req["without"], log)
        without.study(frames)

    def frame(i):
        full = read_picture(frames[i])
        return without.picture(i, full)[0] if without else full
    outputs = {"frames_dir": fdir, "meta": meta_path}
    if without:
        outputs["original"] = os.path.join(out, "original.npz")

    def shot(first, end, most):
        """One lens, one scale and one nearest point for all the frames of a shot."""
        pick = sorted({int(round(v)) for v in np.linspace(first, end - 1, min(most, end - first))})
        small = [fit_side(frame(i), side) for i in pick]
        fov = float(req.get("fov_x") or np.median([md.fov_of(md.moge_pass(moge, im, None, level, False, steps, device, torch)[3],
                                                                   im.shape[1]) for im in small]))
        seen = [measure(im, fov) for im in small]
        scale = world_scale([s[1]["scale"] for s in seen])
        near = min(float(np.nanquantile(s[0], 0.0005)) if np.isfinite(s[0]).any() else 1e9 for s in seen) * scale * 0.85
        sky = max(fg.backdrop_depth(logs(s[0] * scale)) for s in seen)
        ppl.box = None
        if without:
            whole = [fit_side(read_picture(frames[i]), side) for i in pick]
            was = [measure(im, fov)[0] for im in whole]
            farther = np.median([times_as_far(s[0], d, ~without.hidden(i, *d.shape)) for i, s, d in zip(pick, seen, was)])
            np.savez(outputs["original"], frames=pick, depth=np.stack(was).astype(np.float32) * float(farther * scale))
            ppl.box = None
        return {"first": first, "fov_x": fov, "scale": scale, "near": near, "sky": sky,
                "scale_from": "the people" if any(s[1]["count"] for s in seen) else "MoGe-3"}

    if meta.get("grid") != list(size) or [s["first"] for s in meta["shots"]] != begins:
        first_missing(fdir, len(frames), keep=False)     # frames of another grid have other splats
        shots = []
        for a, b in zip(begins, [*begins[1:], len(frames)]):
            progress(0.01 + 0.04 * len(shots) / len(begins), "measuring the lens and the size of the world")
            shots.append(shot(a, b, max(3, 8 // len(begins))))
            s = shots[-1]
            log((f"the shot from frame {a + 1} on" if len(begins) > 1 else "the clip") +
                f": lens {s['fov_x']:.1f}° across, the world's size ×{s['scale']:.3f} ({s['scale_from']})")
        focal = [W / 2 / math.tan(math.radians(s["fov_x"]) / 2) for s in shots]
        widest = min(focal)
        meta = {"grid": list(size), "shots": shots,
                "camera": {"width": W, "height": H, "fx": focal[0], "fy": focal[0], "cx": W / 2, "cy": H / 2},
                "quant": codec.default_quant(max(s["fov_x"] for s in shots), math.degrees(2 * math.atan(H / 2 / widest)))}
        with open(meta_path, "w") as f:
            json.dump(meta, f)
    gh, gw = size
    hstep = int(req.get("hidden_step", 3))
    yx = isn.pixel_grid(gh, gw, device)
    count = gh * gw + len(range(hstep // 2, gh, hstep)) * len(range(hstep // 2, gw, hstep))
    if meta.get("count") != count:
        meta["count"] = count
        with open(meta_path, "w") as f:
            json.dump(meta, f)

    start = first_missing(fdir, len(frames))
    if start:
        log(f"continuing from frame {start + 1} of {len(frames)}")
    writer = FrameWriter(fdir, meta["quant"])
    steady, hold = fg.Stabiliser(), fg.Hold()
    sheet = os.path.join(out, "relief.png")
    t0 = time.time()
    try:
        # when resuming, the last finished frame is measured again so that the next one follows on from it
        for i in range(max(0, start - 1), len(frames)) if start < len(frames) else ():
            here = max((s for s in meta["shots"] if s["first"] <= i), key=lambda s: s["first"])
            fov, scale, near = here["fov_x"], here["scale"], torch.tensor(here["near"], device=device)
            if i == here["first"]:                       # nothing of the shot before goes on in this one
                steady.reset()
                hold.reset()
                ppl.box = None
            full = frame(i)
            img = fit_side(full, side)
            depth, info, weight, _ = measure(img, fov)
            scene = logs(depth * scale)
            measured, moved = steady(scene, img)
            f_px = img.shape[1] / 2 / math.tan(math.radians(fov) / 2)
            pace = {}

            def settle(d, picture):
                rgb = picture.reshape(3, -1).T
                pace["p"] = hold.pace(rgb)
                pace["rgb"] = hold("rgb", rgb, pace["p"])
                jump = hold.prev.get("depth")
                slow = pace["p"]
                if jump is not None and jump.shape == d.reshape(-1).shape:      # a real change of depth is not held
                    slow = torch.maximum(slow, ((d.reshape(-1) - jump).abs() / 0.03).clamp(0, 1)[:, None])
                return hold("depth", d.reshape(-1), slow).reshape(d.shape)

            s = Surface(net, to_tensor(full, device, torch), measured, T(weight), f_px, size, torch, move, here["sky"],
                        settle)
            if i < start:
                hold("raw", _raw(net, s, yx, torch), pace["p"])
                continue
            raw = hold("raw", _raw(net, s, yx, torch), pace["p"])
            d = torch.exp(s.depth).reshape(-1)
            m, cov, col, op = isn.compose(raw, yx, d, pace["rgb"], s.f, s.f, size, near=near)
            scales, quats = isn.cov_to_scale_quat(cov)
            ld, rgb, a = s.band
            op = fg.solid_in_front(op, a.reshape(-1))
            band = fg.patches(torch.log(isn.placed(torch.exp(ld), near)), rgb, a, s.f, s.f, hstep, everywhere=True)
            arrays = [torch.cat([x, band[k]]).float().cpu().numpy() for k, x in
                      (("means", m), ("scales", scales), ("quats", quats), ("colors", col), ("opacity", op))]
            writer.add(i, arrays, i == start or i % every == 0 or i == here["first"],
                       {"people": info["count"], "steady": moved["scale"], "followed": moved["followed"],
                        "edges": round(s.edges, 4), "anchor": s.report.get("disagreement")})
            if info["count"] and not os.path.exists(sheet) or i == len(frames) - 1 and not os.path.exists(sheet):
                box = [round(v * gw / img.shape[1]) for v in info["box"]] if info["box"] else None
                relief_sheet(sheet, (s.image * 255).byte().permute(1, 2, 0).cpu().numpy(),
                             [fg.resize_log(scene, size), s.depth], s.f, box, torch)
            left = (time.time() - t0) / (i - start + 1) * (len(frames) - i - 1)
            progress(0.05 + 0.94 * (i + 1) / len(frames), f"frame {i + 1} of {len(frames)} · "
                     f"{(time.time() - t0) / (i - start + 1):.1f} s per frame · {left / 60:.0f} min left")
    finally:
        writer.close()
    emit("result", outputs=dict(outputs, relief=sheet if os.path.exists(sheet) else None),
         frames=len(frames), count=count, camera=meta["camera"], quant=meta["quant"], shots=meta["shots"],
         **{k: meta["shots"][0][k] for k in ("scale", "scale_from", "fov_x")}, grid=list(size), vram_peak_mib=vram_peak_mib(torch))


def _raw(net, s, yx, torch):
    """The splat numbers of the fixed points; the learned depth offset is left out: videos keep the steady depth."""
    with torch.no_grad():
        raw = net.head.query(net.image.encode(s.x), yx)
    raw[:, 2] = 0
    return raw


def main(req):
    import torch

    env = torch_env(torch)
    if not env["cuda_available"] and not req.get("allow_cpu", False):
        emit("error", code="cuda_unavailable", message="This engine needs an NVIDIA graphics card (CUDA).")
        sys.exit(1)
    device = torch.device("cuda" if env["cuda_available"] else "cpu")
    if device.type == "cuda":
        cap_vram(torch, 0.92)
    (video if req.get("mode") == "video" else photo)(req, device, torch)


if __name__ == "__main__":
    run(main)
