"""Person engine, second step (2D2VR 3.0): the pictures that cameras around the person would have taken at the same time -
runtime 'photo-cu128'. Takes what body_worker.py prepared.

  1. The skeleton is drawn as each camera sees it: that is how the network knows where the cameras are.
  2. 4DAnyone draws six views across the whole circle first; four of them are the references for the rest.
  3. The views of the plan are drawn in groups of six that change from step to step, so they all agree (views_net.py).
  4. Each view becomes pictures again and the person is cut out of it (matte.py).
  5. The body's own outline says whether a view shows the right body in the right place.
  6. Sapiens2 measures the relief of the pictures, the filmed ones and the generated ones: a few per second of a clip.
A photo enters as a clip that stands still; its views are taken at one instant, the one in which least moves.

Request: {"output_dir", "rig", "body", "source", "front_dir", "checkpoint", "adapter", "prompt", "vae_path",
  "birefnet_path", "human_pointmap": null | file, "clip": 121 (pictures the network draws per view; 4k+1), "seed": 42, "allow_cpu": false}
Result: {"outputs": {"views_dir": views/, "views": views.json, "relief_dir": relief/ | null, "sheet": views.jpg}, "views", "frames",
  "usable", "report"}
  views/VV/NNNN.jpg + .png   camera VV (rig.json, "targets"), frame NNNN: the person's own colours + outline
  views.json                 per camera: how well its outline covers the body, and the frames that cannot be trusted
  views.jpg                  all the views side by side, to judge by eye; those that cannot be trusted have a red frame
  relief/VV and relief/front/NNNN.npy   distances (h,w) float32 in metres, true in shape and only roughly in size; 0 = unknown
"""

import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _protocol import (BadInput, cap_vram, emit, free, log, plain, progress, run, torch_env,  # noqa: E402
                       vram_peak_mib)
from pictures import fit_side, load_cutout, mask_at, save_jpg, save_png  # noqa: E402

GOOD = 0.6              # part of the body that the outline of a view must cover


def there_and_back(n, length):
    """The frames of a clip of ``length`` made from n frames: forwards, backwards, forwards…, without jumps."""
    if n > length:
        raise BadInput(f"The views are made of clips of at most {length} frames; this one has {n}.")
    turn = max(1, 2 * n - 2)
    return [min(i % turn, turn - i % turn) if n > 1 else 0 for i in range(length)]


class Clock:
    """Blocks of the network done → progress and the minutes left."""

    def __init__(self, total, first, last, what):
        self.total, self.first, self.last, self.what = total, first, last, what
        self.done, self.start = 0, time.time()

    def __call__(self):
        self.done += 1
        if self.done % 6 and self.done < self.total:
            return
        part = min(1.0, self.done / self.total)
        text = self.what
        if self.done >= 60:                     # the first blocks warm the card up
            left = (time.time() - self.start) * (1 - part) / part
            text += f" · {left / 60:.0f} min left" if left > 90 else " · almost there"
        progress(self.first + (self.last - self.first) * part, text)


def drawings(points, record, body_height, order, device, torch, pool):
    """The skeleton seen by a camera, in the order of the clip: (len(order), 1280, 704, 3) uint8."""
    import body_world as bw
    import numpy as np

    paint, frames = bw.draw(points, record, body_height), sorted(set(order))
    out = torch.empty((len(frames), bw.HEIGHT, bw.WIDTH, 3), dtype=torch.uint8, device=device)
    for a in range(0, len(frames), 16):
        big = torch.from_numpy(np.stack(list(pool.map(paint, frames[a:a + 16])))).to(device).permute(0, 3, 1, 2).float()
        small = torch.nn.functional.interpolate(big, (bw.HEIGHT, bw.WIDTH), mode="bicubic", antialias=True, align_corners=False)
        out[a:a + len(big)] = small.round().clamp(0, 255).byte().permute(0, 2, 3, 1)
    return out[torch.tensor([frames.index(k) for k in order], device=device)]


def generate(req, rig, points, source, order, device, budget, torch):
    """The latents of the views of the plan (views, 48, instants, rows, columns), in RAM."""
    from concurrent.futures import ThreadPoolExecutor

    import views_net as V
    from fdanyone.model.routing import routing_steps, validate_routes
    from fdanyone.views import ViewPlan

    targets, first, plan = rig["targets"], rig["proposals"], ViewPlan.from_dict(rig["plan"])
    routes = routing_steps(view_plan=plan, num_steps=V.STEPS, tcr_stride=2, freeze_after_one_cycle=True)
    validate_routes(routes, len(targets))
    context, seed = V.load_context(req["prompt"]), int(req.get("seed", 42))

    encoder, features = V.SkeletonEncoder(req["checkpoint"], device), []
    with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
        for i, record in enumerate((*first, *targets)):
            features.append(encoder(drawings(points, record, rig["body_height"], order, device, torch, pool)))
            progress(0.01 + 0.06 * (i + 1) / (len(first) + len(targets)), "drawing the body for every camera")
    nothing = encoder.empty(len(order))
    del encoder
    free(torch)

    progress(0.07, "reading the filmed person")
    vae = V.Autoencoder(req["vae_path"], device, log=log)
    filmed = vae.encode(torch.from_numpy(source[order]))[None]
    del vae
    free(torch)

    progress(0.08, "loading the network that draws the views")
    net = V.Views(req["checkpoint"], req["adapter"], device, budget=budget, log=log)
    free(torch)
    groups = len(routes[0]) + (1 if first else 0)
    clock = Clock(groups * V.STEPS * len(net.blocks), 0.12, 0.74, f"drawing {len(targets)} views around the person")
    noise = {"frames": len(order), "height": source.shape[1], "width": source.shape[2]}
    sources = filmed
    if first:
        everyone = tuple(range(len(first)))
        drawn = net.denoise(net.noise(len(first), seed, **noise), filmed, context, features[:len(first)], nothing,
                            [(everyone,)] * V.STEPS, clock)
        sources = torch.cat([filmed.to(drawn.dtype), drawn[list(plan.rcp_reference_indices)]])
    out = net.denoise(net.noise(len(targets), seed, **noise), sources, context, features[len(first):], nothing, routes, clock)
    log(f"the views were drawn in {(time.time() - clock.start) / 60:.1f} min")
    del net
    free(torch)
    return out


def stillest(latents, torch, first=2, last=11):
    """In a clip that stands still, the instant of the latents in which least changes, over all the views."""
    last = min(last, latents.shape[2] - 2)
    z = latents.float()
    change = (z[:, :, 1:] - z[:, :, :-1]).square().mean((0, 1, 3, 4))
    around = change[:-1] + change[1:]                       # of instant i + 1, before and after it
    if last <= first:
        return max(1, latents.shape[2] // 2)
    return int(around[first - 1:last].argmin()) + first


def cut_out(stem, alpha, colours, body):
    """Keeps the person only, writes ``stem``.jpg and .png, and measures the outline against the body's own (bool, any
    size) → (part of the body covered, overlap)."""
    import body_world as bw
    import cv2
    import matte
    import numpy as np

    alone = bw.only_this_one(alpha, body, np.zeros_like(body))
    near = cv2.dilate((alone > 0).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    save_jpg(stem + ".jpg", np.where(near[..., None], colours, 0).astype(np.uint8))
    save_png(stem + ".png", alone)
    small = cv2.resize(alone, body.shape[::-1], interpolation=cv2.INTER_AREA) > 127
    return float((small & body).sum() / max(1, body.sum())), float(matte.overlap(small, body))


def pictures_of(req, rig, surface, latents, folder, device, torch):
    """Decodes and cuts out every view → (per view: [(covered, overlap) per frame], what moved in a photo or None)."""
    from concurrent.futures import ThreadPoolExecutor

    import body_world as bw
    import matte
    import numpy as np
    import views_net as V

    photo, n = rig["mode"] == "photo", rig["frames"]
    vae, cut = V.Autoencoder(req["vae_path"], device, log=log), matte.Matte(req["birefnet_path"], device, log=log)
    until, moved = n, []
    if photo:
        instant = stillest(latents, torch)
        until = 4 * instant + 1                             # the last picture of that instant
    found = []
    with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
        for v, record in enumerate(rig["targets"]):
            if device.type == "cuda":
                torch.cuda.empty_cache()
            frames = vae.decode(latents[v], until)
            where = os.path.join(folder, f"{v:02d}")
            os.makedirs(where, exist_ok=True)
            if photo:
                pick = frames[-2]
                body = bw.rough_outline(surface[0], record)
                rgb = pick.to(device).permute(2, 0, 1)[None].float() / 255
                alpha = cut.closely(rgb, mask_at(body, pick.shape[:2]))
                with torch.inference_mode():
                    colours = matte.own_colours(rgb, alpha)
                alpha = (alpha[0, 0] * 255).round().byte().cpu().numpy()
                colours = (colours[0] * 255).round().byte().permute(1, 2, 0).cpu().numpy()
                shown = torch.from_numpy(alpha > 127)
                if shown.any():
                    moved.append(float((frames[-4][shown].float() - pick[shown].float()).abs().mean()))
                found.append([cut_out(os.path.join(where, "0000"), alpha, colours, body)])
            else:
                jobs = [pool.submit(cut_out, os.path.join(where, f"{i:04d}"), alpha, colours, bw.rough_outline(surface[i], record))
                        for i, (alpha, colours) in enumerate(cut.run(f.numpy() for f in frames))]
                found.append([j.result() for j in jobs])
            progress(0.75 + 0.2 * (v + 1) / len(rig["targets"]), f"view {v + 1} of {len(rig['targets'])}: the person cut out")
    return found, float(np.mean(moved)) if moved else None


def judge(found, targets):
    """What the outlines say of each view. → (records for views.json, is the set usable)."""
    import numpy as np

    out = []
    for record, frames in zip(targets, found):
        covered, same = np.array(frames).T
        out.append({"id": record["id"], "yaw": record["yaw"], "pitch": record["pitch"],
                    "covered": round(float(np.median(covered)), 3), "overlap": round(float(np.median(same)), 3),
                    "bad_frames": np.flatnonzero(covered < GOOD).tolist()})
        out[-1]["good"] = len(out[-1]["bad_frames"]) <= 0.3 * len(frames)
    good = sum(v["good"] for v in out)
    return out, good >= max(4, 0.7 * len(out))


def contact_sheet(path, folder, targets, views, frame, height=360):
    """views.jpg: what the network drew at one instant, a row for each height of the cameras."""
    import cv2
    import numpy as np

    rows = {}
    for v, (record, view) in enumerate(zip(targets, views)):
        rgb, _ = load_cutout(os.path.join(folder, f"{v:02d}", f"{frame:04d}"))
        tile = cv2.resize(rgb, (round(rgb.shape[1] * height / rgb.shape[0]), height), interpolation=cv2.INTER_AREA)
        if not view["good"] or frame in view["bad_frames"]:
            tile = cv2.rectangle(tile.copy(), (0, 0), (tile.shape[1] - 1, height - 1), (230, 40, 40), 6)
        rows.setdefault(round(record["pitch"]), []).append((record["yaw"], tile))
    lines = []
    for _, line in sorted(rows.items(), reverse=True):
        tiles = [t for _, t in sorted(line, key=lambda x: x[0])]
        lines += [tiles[i:i + 12] for i in range(0, len(tiles), 12)]
    wide = max(sum(t.shape[1] for t in line) for line in lines)
    strips = [np.concatenate(line, 1) for line in lines]
    save_jpg(path, np.concatenate([np.pad(x, ((0, 0), (0, wide - x.shape[1]), (0, 0))) for x in strips]), 88)


def relief_of(net, rgb, outline, lens, device, torch, side=1152):
    """The distances Sapiens2 sees in a cut-out picture, for a lens of ``lens`` pixels; 0 outside and at the edges, where
    they jump."""
    import cv2
    import human_geometry as hg
    import numpy as np

    part = outline[..., None] / 255.0
    img = fit_side((rgb * part + 128 * (1 - part)).round().astype(np.uint8), side)
    mask = cv2.resize(outline, img.shape[1::-1], interpolation=cv2.INTER_AREA) > 150
    box, depth = hg.crop_box(mask), np.zeros(mask.shape, np.float32)
    if box is None:
        return depth
    y0, y1, x0, x1 = box
    depth[y0:y1, x0:x1] = hg.pointmap_depth(net, img, box, lens * img.shape[1] / rgb.shape[1], torch, device)[0]
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0)
    k = np.ones((5, 5), np.uint8)
    inner = cv2.erode(mask.astype(np.uint8), k) > 0
    jump = cv2.dilate(depth, k[:3, :3]) > 1.04 * np.maximum(cv2.erode(depth, k[:3, :3]), 1e-6)
    return np.where(inner & ~(cv2.dilate(jump.astype(np.uint8), k[:3, :3]) > 0), depth, 0).astype(np.float32)


def reliefs(req, rig, views, rest, folder, device, torch):
    """Relief maps of the filmed pictures and of the good views → how many. They help the shape; without them (no model,
    or a failure) the splats are learned from the pictures alone."""
    import human_geometry as hg
    import numpy as np

    n, photo = rig["frames"], rig["mode"] == "photo"
    jobs = [(req["front_dir"], "front", f, rig["front"][f]["K"][0][0]) for f in sorted({*range(0, n, 4), rest})]
    for v, (record, view) in enumerate(zip(rig["targets"], views)):
        if view["good"]:
            jobs += [(os.path.join(req["output_dir"], "views", f"{v:02d}"), f"{v:02d}", f, record["K"][0][0])
                     for f in sorted({*range(0, n, 8), rest}) if f not in view["bad_frames"]]
    try:
        net, _ = hg.load(req["human_pointmap"], "pointmap", device, torch)
        for i, (where, name, f, lens) in enumerate(jobs):
            os.makedirs(os.path.join(folder, name), exist_ok=True)
            depth = relief_of(net, *load_cutout(os.path.join(where, f"{f:04d}")), lens, device, torch, 1152 if photo else 768)
            np.save(os.path.join(folder, name, f"{f:04d}.npy"), depth)
            progress(0.95 + 0.04 * (i + 1) / len(jobs), "measuring the relief of the views")
        return len(jobs)
    except Exception as e:  # noqa: BLE001 - an improvement, not a requirement
        log(f"the relief of the views could not be measured ({type(e).__name__}: {str(e)[:200]})")
        return 0


def main(req):
    import torch

    env = torch_env(torch)
    if not env["cuda_available"] and not req.get("allow_cpu", False):
        emit("error", code="cuda_unavailable", message="This engine needs an NVIDIA graphics card (CUDA).")
        sys.exit(1)
    device, budget = torch.device("cuda" if env["cuda_available"] else "cpu"), None
    if device.type == "cuda":
        budget = int(cap_vram(torch, 0.94, 500) * torch.cuda.get_device_properties(0).total_memory)
    make(req, device, budget, torch)


def make(req, device, budget, torch):
    import numpy as np

    out = req["output_dir"]
    folder, kept = os.path.join(out, "views"), os.path.join(out, "latents.pt")
    os.makedirs(folder, exist_ok=True)
    with open(req["rig"], encoding="utf-8") as f:
        text = f.read()
    rig, clip = json.loads(text), int(req.get("clip") or 121)
    with np.load(req["body"]) as body:
        points, surface, rest = body["points"], body["surface"], int(body["rest"])
    source, order = np.load(req["source"], mmap_mode="r"), there_and_back(rig["frames"], clip)

    # an interrupted run goes on with the views it had already drawn
    name = hashlib.sha256(f"{text}|{clip}|{req.get('seed', 42)}".encode() + points.tobytes() + source[0].tobytes()).hexdigest()
    latents = None
    if os.path.exists(kept):
        saved = torch.load(kept, map_location="cpu", weights_only=True)
        latents = saved["latents"] if saved["name"] == name else None
    if latents is None:
        latents = generate(req, rig, points, source, order, device, budget, torch)
        torch.save({"name": name, "latents": latents}, kept + ".part")
        os.replace(kept + ".part", kept)
    else:
        log("the views of an interrupted run are used")
    free(torch)

    progress(0.75, "turning the views into pictures")
    found, moved = pictures_of(req, rig, surface, latents, folder, device, torch)
    views, usable = judge(found, rig["targets"])
    good = [v for v in views if v["good"]]
    report = {"good_views": len(good), "covered": float(np.median([v["covered"] for v in views])),
              "overlap": float(np.median([v["overlap"] for v in views])), "still_photo_moved": moved, "clip": clip}
    log(f"{len(good)} of {len(views)} views show the body where it should be (covered {report['covered']:.0%}, "
        f"overlap {report['overlap']:.0%})" + (f"; the photo moved {moved:.1f} levels" if moved is not None else ""))
    with open(os.path.join(out, "views.json"), "w", encoding="utf-8") as f:
        json.dump({"frames": rig["frames"], "views": views, "usable": usable, "report": report}, f, default=plain)
    contact_sheet(os.path.join(out, "views.jpg"), folder, rig["targets"], views, rig["frames"] // 2)
    relief = os.path.join(out, "relief")
    if usable and req.get("human_pointmap"):
        free(torch)
        report["reliefs"] = reliefs(req, rig, views, rest, relief, device, torch)
    os.remove(kept)
    emit("result", outputs={"views_dir": folder, "views": os.path.join(out, "views.json"),
                            "relief_dir": relief if report.get("reliefs") else None, "sheet": os.path.join(out, "views.jpg")}, views=len(views),
         frames=rig["frames"], usable=usable, report=report, vram_peak_mib=vram_peak_mib(torch))


if __name__ == "__main__":
    run(main)
