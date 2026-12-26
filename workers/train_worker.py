"""Person engine, third step (2D2VR 3.0): from the pictures all around to splats - runtime 'render-cu124' (gsplat).
Takes what body_worker.py and views_worker.py prepared; the learning itself is in train_person.py.

Request: {"output_dir", "rig": rig.json, "body": body.npz, "front_dir", "views_dir", "views": views.json,
  "relief_dir": null | folder, "vgg": null | file, "splats": 400000, "steps": 12000, "keyframe_interval": 30,
  "seed": 0, "allow_cpu": false}
Result, photo: {"outputs": {"splats": person.npz, "around": around.jpg}, "camera", "count", "report"}
Result, video: {"outputs": {"frames_dir": frames/, "meta": video_meta.json, "around"}, "frames", "count", "camera",
  "quant", "fov_x", "report"}: frames/NNNNNN.bin (splv_codec) and NNNNNN.bin.json, as front_worker.py writes them;
  outputs.provenance: provenance.npy, one uint8 per splat (splat_io.py).
The splats are in the frame of the filming camera, in the metres of the body model.
"""

import json
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _protocol import (cap_vram, emit, free, log, plain, progress, run, torch_env, vram_peak_mib)  # noqa: E402
from pictures import load_cutout, save_jpg_plain  # noqa: E402


class Album:
    """The cut-out pictures: (rgb (H,W,3), outline (H,W)) uint8 tensors and the person's box (top, left, bottom, right).
    The few of a photo stay on the card; those of a clip are read by some threads a little before they are needed."""

    def __init__(self, stems, device, keep, torch, threads=8, ahead=24):
        self.stems, self.device, self.torch, self.ahead = stems, device, torch, ahead
        self.kept = {} if keep else None
        self.pool, self.queue, self.jobs = ThreadPoolExecutor(threads), deque(), deque()

    def follow(self, wanted):
        """The pictures that will be asked for, in order."""
        self.queue = deque(wanted)

    def read(self, camera, frame):
        rgb, outline = load_cutout(self.stems(camera, frame))
        solid = outline > 127
        rows, cols = solid.any(1).nonzero()[0], solid.any(0).nonzero()[0]
        box = (int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1) if len(rows) else (0, 0, *outline.shape)
        pictures = [self.torch.from_numpy(x) for x in (rgb, outline)]
        if self.device.type == "cuda":
            pictures = [x.pin_memory() for x in pictures]
        return *pictures, box

    def __call__(self, camera, frame):
        key = camera, frame
        if self.kept is not None:
            if key not in self.kept:
                rgb, outline, box = self.read(*key)
                self.kept[key] = rgb.to(self.device), outline.to(self.device), box
            return self.kept[key]
        while self.queue and len(self.jobs) < self.ahead:
            k = self.queue.popleft()
            self.jobs.append((k, self.pool.submit(self.read, *k)))
        if self.jobs and self.jobs[0][0] == key:
            return self.jobs.popleft()[1].result()
        return self.read(*key)


class Perceptual:
    """How different two pictures look to a network that recognises things (VGG-19, Simonyan and Zisserman 2015; the
    layers and weights with which 4DAnyone trains its own splats)."""

    LAYERS = {2: 2.6, 4: 4.8, 6: 3.7, 10: 5.6, 14: 0.15}
    HALVE = (2, 4, 8, 12)

    def __init__(self, path, device, torch):
        from tensor_file import TensorFile

        f, self.torch = TensorFile(path), torch
        # not float16: what a pixel adds to a mean over a picture is so little that its gradient would be zero
        half = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        self.dtype = torch.bfloat16 if half else torch.float32
        self.weights = [tuple(f.get(f"conv{i}.{k}").to(device, self.dtype) for k in ("weight", "bias")) for i in range(1, 15)]
        self.mean = torch.tensor([123.68, 116.779, 103.939], device=device)

    def layers(self, picture):
        F = self.torch.nn.functional
        x = (picture * 255 - self.mean).permute(2, 0, 1)[None].to(self.dtype)
        for i, (w, b) in enumerate(self.weights, 1):
            x = F.relu(F.conv2d(x, w, b, padding=1))
            if i in self.LAYERS:
                yield i, x.float()
            if i in self.HALVE:
                x = F.avg_pool2d(x, 2)

    def __call__(self, a, b):
        with self.torch.no_grad():
            want = dict(self.layers(b))
        return sum((x - want[i]).abs().mean() / self.LAYERS[i] for i, x in self.layers(a)) / 255


def small_outlines(stems, device, torch, pool, rows=160):
    """Outlines about ``rows`` pixels high: a list of (h,w) tensors, 0…1."""
    import numpy as np
    from PIL import Image

    def read(stem):
        with Image.open(stem + ".png") as im:
            return np.array(im.convert("L").reduce(max(1, round(im.height / rows))), np.float32) / 255

    return [torch.from_numpy(x).to(device) for x in pool.map(read, stems)]


def share_that_agrees(shots):
    """Of n outlines, how many must agree: one may be wrong when there are five or more, one in eight when many."""
    return min(0.88, (shots - 1) / shots - 1e-3) if shots >= 5 else 0.99


def unconfirmed(cameras, stems, surface, frames, device, torch):
    """{(camera, frame): (h,w) bool}: parts of the outlines of the generated views that the others do not confirm."""
    import hull

    out, share = {}, []
    with ThreadPoolExecutor(8) as pool:
        for f in frames:
            who = [c for c, cam in enumerate(cameras) if f in cam.frames]
            shots = [cameras[c].shot(f, alpha=a) for c, a in zip(who, small_outlines([stems(c, f) for c in who], device, torch, pool))]
            if len(shots) < 4:
                continue
            block = hull.solid(surface[f], shots, voxel=0.02, agree=share_that_agrees(len(shots)))
            if not block["full"].any():
                continue
            for c, s in zip(who, shots):
                d = hull.doubts(block, s, margin=3)
                share.append(float(d.sum() / s["alpha"].sum().clamp(min=1)))
                if c and d.any():
                    out[c, f] = d
    return out, (sum(share) / len(share) if share else 0.0)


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
    import body_motion as bm
    import gs_render
    import numpy as np
    import splat_io
    import train_person as tp

    out = req["output_dir"]
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(int(req.get("seed", 0)))
    with open(req["rig"], encoding="utf-8") as f:
        rig = json.load(f)
    with open(req["views"], encoding="utf-8") as f:
        seen = json.load(f)["views"]
    with np.load(req["body"]) as d:
        body = {k: d[k] for k in ("surface", "rest", "place", "turn", "nodes", "along", "links")}
    n, photo = rig["frames"], rig["mode"] == "photo"

    # the cameras: the one that filmed, then the generated ones that can be trusted
    film, front = rig["filmed"], rig["front"]
    cameras = [tp.Camera([f["K"] for f in front], film["w2c"], front[0]["width"], front[0]["height"], range(n), device)]
    folders = [req["front_dir"]]
    for v, (t, s) in enumerate(zip(rig["targets"], seen)):
        if s["good"]:
            cameras.append(tp.Camera(t["K"], t["w2c"], t["width"], t["height"], set(range(n)) - set(s["bad_frames"]), device))
            folders.append(os.path.join(req["views_dir"], f"{v:02d}"))
    stems = lambda c, f: os.path.join(folders[c], f"{f:04d}")                                        # noqa: E731
    log(f"learning from the {'photo' if photo else 'clip'} and {len(cameras) - 1} of {len(seen)} generated views")
    surface = torch.from_numpy(body["surface"]).float()
    album = Album(stems, device, photo, torch)

    progress(0.01, "comparing the outlines of the views")
    doubt, share = unconfirmed(cameras, stems, surface.to(device) if photo else _Each(surface, device), range(n), device, torch)
    log(f"{share:.1%} of the outlines are not confirmed by the other views and are left out")

    relief = Reliefs(req.get("relief_dir"), folders, device, photo, torch)
    motion, rest = bm.Motion(body, device, torch), int(body["rest"])
    skin = surface[rest].to(device)
    shots = []
    for c, cam in enumerate(cameras):
        if rest in cam.frames:
            rgb, outline, _ = album.read(c, rest)
            shots.append(cam.shot(rest, rgb.to(device).float() / 255, outline.to(device).float() / 255))
            shots[-1]["depth"] = relief(c, rest)
    progress(0.03, "the first splats")
    count, steps = int(req.get("splats", 400_000)), int(req.get("steps", 12_000))
    first, block = tp.first_splats(skin, shots, count, voxel=float(req.get("voxel", 0.008)), agree=share_that_agrees(len(shots)))
    nodes, weights, home, _ = motion.bind(first.pop("x"), skin, rest)
    person = tp.Person(dict(first, home=home, nodes=nodes, weights=weights), motion)
    free(torch)

    began = time.time()

    def tick(i, total):
        if i % max(1, total // 100) == 0 or i == total:
            left = (time.time() - began) * (total - i) / i / 60
            progress(0.05 + 0.8 * i / total, f"learning the splats, {i} of {total} steps" + (f" · {left:.0f} min left" if left > 1.5 else ""))

    trainer = tp.Trainer(person, cameras, album, steps, doubt=lambda c, f: doubt.get((c, f)), relief=relief,
                         perceptual=Perceptual(req["vgg"], device, torch) if req.get("vgg") else None,
                         limit=int(req.get("pixels", 1_000_000)), seed=int(req.get("seed", 0)), tick=tick)
    album.follow([(c, f) for f, looks in trainer.plan for c in looks])
    trainer.run()
    minutes = (time.time() - began) / 60
    slips = trainer.slips()
    log(f"{steps} steps in {minutes:.1f} min, drawing with {gs_render.ENGINE}; the views put their details up to "
        f"{max(slips, default=0):.1f} px from their place")
    del trainer
    free(torch)

    progress(0.86, "tidying up")
    some = sorted({int(round(v)) for v in np.linspace(0, n - 1, min(n, 6))})
    removed = tp.tidy(person, cameras, album, some)
    added = tp.close_gaps(person, block, skin, shots, rest)
    tp.in_order(person)
    report = {"steps": steps, "minutes": round(minutes, 2), "engine": gs_render.ENGINE, "views_used": len(cameras) - 1,
              "unconfirmed": round(share, 4), "views_off_px": slips, "removed": removed, "closed": added, "relief": relief.found,
              "front_db": fit(person, cameras[:1], album, some, torch), "views_db": fit(person, cameras[1:], album, some[:3], torch, 1)}
    log(f"{len(person):,} splats; they match the {'photo' if photo else 'film'} at {report['front_db']} dB and the views at "
        f"{report['views_db']} dB; removed {removed}, {added:,} added where no camera saw")
    around = os.path.join(out, "around.jpg")
    sheet(around, person, cameras, n // 2, torch)

    K = film["K"]
    camera = {"width": film["width"], "height": film["height"], "fx": K[0][0], "fy": K[1][1], "cx": K[0][2], "cy": K[1][2]}
    common = {"camera": camera, "count": len(person), "report": report, "vram_peak_mib": vram_peak_mib(torch)}
    w2c = torch.tensor(film["w2c"], dtype=torch.float32, device=device)
    if photo:
        s = tp.before_camera(person, 0, w2c[0])
        s["provenance"] = where_from(person, 0.5, torch)
        path = os.path.join(out, "person.npz")
        splat_io.save(path, s, camera, {"report": report})
        progress(1.0, "done")
        emit("result", outputs={"splats": path, "around": around}, **common)
    else:
        save_clip(req, person, w2c, camera, film, around, common, n)


class _Each:
    """The skins of a clip, sent to the card one at a time."""

    def __init__(self, x, device):
        self.x, self.device = x, device

    def __getitem__(self, i):
        return self.x[i].to(self.device)


class Reliefs:
    """The relief measured in some of the pictures (views_worker.py): folder/front or VV/NNNN.npy, (h,w) in metres."""

    def __init__(self, folder, folders, device, keep, torch):
        import glob

        self.device, self.keep, self.torch, self.files = device, keep, torch, {}
        for c, pictures in enumerate(folders) if folder else ():
            for p in glob.glob(os.path.join(glob.escape(os.path.join(folder, os.path.basename(pictures))), "*.npy")):
                self.files[c, int(os.path.basename(p)[:-4])] = p
        self.found = len(self.files)

    def __call__(self, camera, frame):
        import numpy as np

        x = self.files.get((camera, frame))
        if isinstance(x, str):
            x = self.torch.from_numpy(np.load(x)).to(self.device)
            if self.keep:
                self.files[camera, frame] = x
        return x


def where_from(person, often, torch):
    """Provenance of each splat: filmed (at least ``often`` of the time), drawn by the network, or only there to close a gap."""
    import splat_io

    return torch.where(person.filmed < 0, splat_io.UNKNOWN, torch.where(person.filmed > often, splat_io.INFERRED, splat_io.GENERATIVE))


def draw(person, cam, frame, real, torch, most=1280, back=0.0):
    """→ (colours over a grey ``back``, coverage) as a camera shows the person, at most ``most`` pixels high."""
    from gs_render import render

    k = min(1.0, most / cam.height)
    h, w = round(cam.height * k), round(cam.width * k)
    K, w2c = cam.at(frame)
    with torch.no_grad():
        means, quats, _ = person.place(frame, real)
        rgb, cover, _ = render(means, quats, person.splats["size"].exp(), person.opacity(frame), person.colours(frame),
                               torch.diag(K.new_tensor([w / cam.width, h / cam.height, 1])) @ K, w2c, h, w)
    return rgb + (1 - cover[..., None]) * back, cover


def fit(person, cameras, album, frames, torch, first=0):
    """Mean peak signal-to-noise ratio (dB) of the splats against the pictures, inside the person."""
    out = []
    for c, cam in enumerate(cameras, first):
        for f in frames:
            if f not in cam.frames:
                continue
            rgb, cover = draw(person, cam, f, c == 0, torch)
            want, mask = (x.to(rgb.device).float() / 255 for x in album.read(c, f)[:2])
            want = torch.cat([want * mask[..., None], mask[..., None]], 2).permute(2, 0, 1)[None]
            want = torch.nn.functional.interpolate(want, rgb.shape[:2], mode="area")[0].permute(1, 2, 0)
            there = (want[..., 3] > 0.02) | (cover > 0.02)
            out.append(10 * math.log10(1 / max(1e-9, float(((rgb - want[..., :3])[there] ** 2).mean()))))
    return round(sum(out) / len(out), 2) if out else None


def sheet(path, person, cameras, frame, torch, height=560):
    """around.jpg: the person from up to eight places around them."""
    import numpy as np

    some = [cameras[1 + round(i)] for i in np.linspace(0, len(cameras) - 2, min(8, len(cameras) - 1))]
    tiles = [draw(person, c, frame, False, torch, height, 0.94)[0].clamp(0, 1) for c in some]
    row = (torch.cat([t for t in tiles], 1) * 255).round().byte().cpu().numpy()
    if len(some) > 4:
        half = row.shape[1] // len(some) * (len(some) // 2)
        row = np.concatenate([row[:, :half], row[:, half:half * 2]])
    save_jpg_plain(path, row)


def save_clip(req, person, w2c, camera, film, around, common, n):
    import numpy as np
    import splv_codec as codec
    import torch
    from front_worker import FrameWriter

    import train_person as tp

    folder = os.path.join(req["output_dir"], "frames")
    os.makedirs(folder, exist_ok=True)
    fov_y = math.degrees(2 * math.atan(camera["height"] / 2 / camera["fy"]))
    quant, every = codec.default_quant(film["fov_x"], fov_y), int(req.get("keyframe_interval", 30))
    writer = FrameWriter(folder, quant)
    try:
        for i in range(n):
            s = tp.before_camera(person, i, w2c[i])
            writer.add(i, [s[k].float().cpu().numpy() for k in ("means", "scales", "quats", "colors", "opacity")], i % every == 0, {})
            progress(0.9 + 0.09 * (i + 1) / n, f"writing frame {i + 1} of {n}")
    finally:
        writer.close()
    meta = os.path.join(req["output_dir"], "video_meta.json")
    with open(meta, "w", encoding="utf-8") as f:
        json.dump({"quant": quant, "camera": camera, "count": len(person), "fov_x": film["fov_x"]}, f, default=plain)
    kinds = os.path.join(req["output_dir"], "provenance.npy")
    np.save(kinds, where_from(person, 0.1, torch).cpu().numpy().astype(np.uint8))
    emit("result", outputs={"frames_dir": folder, "meta": meta, "around": around, "provenance": kinds}, frames=n, quant=quant,
         fov_x=film["fov_x"], **common)


if __name__ == "__main__":
    run(main)
