"""Person engine, first step (2D2VR 3.0): who is in the picture, their body in 3D and the cameras to put around them -
runtime 'photo-cu128'. One photo, or the frames of a clip.

  1. MoGe-3 measures the lens, the vertical (from floors and walls) and how far the person is.
  2. Sapiens2 finds the people; one person is chosen and followed (body_world.main_person).
  3. BiRefNet cuts them out, with hair and what they hold (matte.py).
  4. SAM 3D Body gives their skeleton and skin in every frame (human_body.py); body_world.steady makes them one body.
  5. body_world sets the stage: level, the person facing +z, with the generated cameras around it.
Nothing is generated here. The next step (views_worker.py) makes the pictures those cameras would see.

Request: {"mode": "photo" | "video", "output_dir", "image" | "frames": [...], "fps", "fov_x": null | degrees,
  "moge_path", "human_seg", "body_ckpt", "body_rig", "birefnet_path",
  "views": {"per_layer": 24, "pitches": [15], "span": 360}, "front_side": 2560, "allow_cpu": false}
Result: {"outputs": {"rig": rig.json, "body": body.npz, "source": source.npy, "front_dir": front/, "check": body.jpg},
  "frames", "report"}
  rig.json   the stage, the filming camera on it (one per frame), the cameras to generate, the crop of each frame
  body.npz   points (F,70,3) and surface (F,V,3) on the stage, faces (T,3), and how the skin moves (body_motion.handles)
  source.npy (F,1280,704,3) uint8: the filmed person as the view network takes them
  front/     NNNN.jpg + NNNN.png: the filmed person cropped in high resolution, own colours + outline
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _protocol import (BadInput, cap_vram, emit, free, log, plain, progress, run, torch_env,  # noqa: E402
                       vram_peak_mib)
from front_worker import load_moge  # noqa: E402
from pictures import crop, fit_side, mask_at, read_picture, save_jpg, save_png  # noqa: E402


def key_frames(n, most=5):
    import numpy as np

    return sorted({int(round(v)) for v in np.linspace(0, n - 1, min(most, n))})


def measure_scene(req, pictures, device, torch):
    """MoGe-3 on the key frames → (field of view, how it was chosen, {frame: (depth, normals) at up to 1024 px})."""
    import metric_depth as md
    import numpy as np

    keys = key_frames(len(pictures))
    moge = load_moge(req["moge_path"], device)
    small = {k: fit_side(pictures[k], int(req.get("moge_max_side", 1024))) for k in keys}

    def look(img, fov):
        depth, normal, _, K = md.moge_pass(moge, img, fov, 9, False, int(req.get("refine_steps", 2)), device, torch)
        return depth, normal, md.fov_of(K, img.shape[1])

    first = {k: look(small[k], None) for k in keys}
    guess = float(np.median([f[2] for f in first.values()]))
    fov, _, note = md.lens_choice(req.get("fov_x"), {"MoGe": guess})
    out = {}
    for k, (depth, normal, own) in first.items():
        if abs(own - fov) > 0.02 * fov:
            depth, normal, _ = look(small[k], fov)
        if normal is None:
            normal = md.normals_from_depth(depth, small[k].shape[1] / 2 / math.tan(math.radians(fov) / 2))
        out[k] = depth, normal
    return float(fov), note, out


def find_person(req, pictures, device, torch):
    """Sapiens2 → the person's masks (F,H,W) bool, everyone else's, how many people there are at once."""
    import body_world as bw
    import human_geometry as hg
    import numpy as np

    net, _ = hg.load(req["human_seg"], "seg", device, torch)
    small = []
    for i, p in enumerate(pictures):
        small.append(hg.people_mask(net, fit_side(p, 1024), torch, device))
        progress(0.12 + 0.06 * (i + 1) / len(pictures), "looking for the person")
    del net
    everyone = np.stack(small)
    person, most = bw.main_person(everyone, log)
    if person is None:
        raise BadInput("No person was found. Views around someone need one person that can be seen well; for anything else "
                       "choose Front.", "no_person")
    if person.any((1, 2)).mean() < 0.8:
        raise BadInput("The person is only visible in part of the clip. Choose a stretch in which they are always seen.")
    return person, everyone & ~person, most


def outlines(req, pictures, person, others, device, torch):
    """BiRefNet → the outline (H,W) uint8 of the person in each picture and their own colours. Where the network misses
    the person, Sapiens2's mask is used. Pictures are handled one by one: a list of (outline, colours)."""
    import body_world as bw
    import cv2
    import matte
    import numpy as np

    cut = matte.Matte(req["birefnet_path"], device, log=log)
    out, missed = [], 0
    h, w = pictures[0].shape[:2]
    if len(pictures) == 1:
        rgb = torch.from_numpy(pictures[0].copy()).to(device).permute(2, 0, 1)[None].float() / 255
        alpha = cut.closely(rgb, mask_at(person[0], (h, w)))
        with torch.inference_mode():
            colours = matte.own_colours(rgb, alpha)
        made = [((alpha[0, 0] * 255).round().byte().cpu().numpy(), (colours[0] * 255).round().byte().permute(1, 2, 0).cpu().numpy())]
    else:
        made = cut.run(pictures)
    for i, (alpha, colours) in enumerate(made):
        mine, rest = mask_at(person[i], (h, w)), mask_at(others[i], (h, w))
        alone = bw.only_this_one(alpha, mine, rest)
        if mine.any() and (alone[mine] > 127).mean() < 0.7:
            alone, colours, missed = cv2.GaussianBlur(mine.astype(np.uint8) * 255, (0, 0), max(h, w) / 1000), pictures[i], missed + 1
        out.append((alone, colours))
        progress(0.2 + 0.1 * (i + 1) / len(pictures), "cutting out the person")
    if missed:
        log(f"the outline missed the person in {missed} of {len(pictures)} pictures; the body mask is used there")
    return out, missed


def fill_gaps(found):
    """Frames without a body take the one between their neighbours."""
    import numpy as np

    know = [i for i, f in enumerate(found) if f is not None]
    points, surface = (np.stack([found[k][key] for k in know]) for key in ("points", "surface"))
    if len(know) == len(found):
        return points, surface
    at = np.interp(np.arange(len(found)), know, np.arange(len(know)))
    lo, t = np.floor(at).astype(int), (at % 1)[:, None, None]
    hi = np.minimum(lo + 1, len(know) - 1)
    return tuple(x[lo] * (1 - t) + x[hi] * t for x in (points, surface))


def distance_ratio(depth, surface, mask, K):
    """How far the scene's measurement puts the person, over how far the body model does: the median over the parts of
    the skin nearest to the camera. depth (h,w) and mask (h,w); K for that size."""
    import body_world as bw
    import numpy as np

    h, w = depth.shape
    cell = max(4, round(max(h, w) / 128))
    xy, z = np.floor(bw.project(surface, K) / cell).astype(int), surface[:, 2]
    rows, cols = h // cell, w // cell
    ok = (z > 0.05) & (xy >= 0).all(1) & (xy[:, 0] < cols) & (xy[:, 1] < rows)
    near = np.full((rows, cols), np.inf)
    np.minimum.at(near, (xy[ok, 1], xy[ok, 0]), z[ok])
    middle = np.s_[cell // 2:rows * cell:cell, cell // 2:cols * cell:cell]
    d, m = depth[middle], mask[middle]
    use = m & np.isfinite(near) & np.isfinite(d)
    return float(np.median(d[use] / near[use])) if use.sum() >= 10 else None


def check_picture(path, picture, body, K, faces, outline):
    """body.jpg: the picture and the body found in it (skin and skeleton), to judge by eye."""
    import body_world as bw
    import cv2
    import numpy as np
    from fdanyone.skeleton.keypoints import LINKS

    h, w = picture.shape[:2]
    k = min(1.0, 1100 / max(h, w))
    size = (round(w * k), round(h * k))
    img = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
    Kk = np.diag([k, k, 1.0]) @ K
    skin = bw.silhouette(body["surface"], faces, Kk, np.eye(4), size[1], size[0])
    over = img.copy()
    over[skin] = (0.45 * over[skin] + 0.55 * np.array([90, 170, 255])).astype(np.uint8)
    edge = cv2.morphologyEx((cv2.resize(outline, size) > 127).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    over[edge] = (255, 220, 0)
    xy = np.round(bw.project(body["points"], Kk)).astype(int)
    for _, a, b, colour, thick in LINKS:
        cv2.line(over, tuple(map(int, xy[a])), tuple(map(int, xy[b])), tuple(int(c) for c in colour), 3 if thick else 1, cv2.LINE_AA)
    save_jpg(path, np.concatenate([img, over], 1), 90)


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
    import body_motion
    import body_world as bw
    import human_body
    import numpy as np
    from fdanyone.skeleton.renderer import estimate_body_height

    out = req["output_dir"]
    front = os.path.join(out, "front")
    os.makedirs(front, exist_ok=True)
    pictures = [read_picture(p) for p in (req["frames"] if req["mode"] == "video" else [req["image"]])]
    n, (h, w), fps = len(pictures), pictures[0].shape[:2], float(req.get("fps") or 30)

    progress(0.01, "measuring the lens and the scene")
    fov, note, scene = measure_scene(req, pictures, device, torch)
    free(torch)
    log("the lens: " + note)
    f = w / 2 / math.tan(math.radians(fov) / 2)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])

    person, others, most = find_person(req, pictures, device, torch)
    free(torch)
    if most > 1:
        log(f"there are {most} people; the views are made of one: the largest and most central")
    cut, missed = outlines(req, pictures, person, others, device, torch)
    free(torch)

    progress(0.31, "loading the body model")
    model = human_body.Body(req["body_ckpt"], req["body_rig"], device)
    found = []
    for i, p in enumerate(pictures):
        mask = mask_at(person[i], (h, w))
        found.append(model(p, mask, K) if mask.sum() > 100 else None)
        progress(0.36 + 0.44 * (i + 1) / n, f"the body in frame {i + 1} of {n}" if n > 1 else "the body in 3D")
    faces = np.asarray(model.faces)
    del model
    free(torch)

    progress(0.82, "setting the cameras around the person")
    seen, skin = fill_gaps(found)
    points, surface, report = bw.steady(seen, skin, fps)
    first, sure, up_from = bw.body_up(points)
    normals = []
    for k, (depth, normal) in scene.items():
        there = np.isfinite(depth) & ~mask_at(person[k] | others[k], depth.shape)
        normals.append(normal[there][::max(1, int(there.sum() // 20000))])
    up, share = bw.vertical(np.concatenate(normals), first, sure)
    if up is None:
        up = first
    else:
        up_from = "floors and walls"
    log(f"the vertical comes from {up_from} ({share:.0%} of the surfaces agree)")
    stage = bw.Stage(points, surface, up, fps)
    if stage.follows:
        log(f"the person moves about {stage.travel:.1f} m: the cameras go with them")
    on_stage, skin_on_stage = stage.place(points), stage.place(surface)

    ratios = [r for k, (depth, _) in scene.items() if (r := distance_ratio(
        depth, surface[k], mask_at(person[k], depth.shape), np.diag([depth.shape[1] / w, depth.shape[0] / h, 1]) @ K))]
    fits = [_overlap(surface[k], faces, K, mask_at(person[k], (h, w))) for k in key_frames(n)]
    if np.median(fits) < 0.25:
        raise BadInput("What was found does not have the shape of a person. Views around someone need one person that can be "
                       "seen well; for anything else choose Front.", "no_person")
    if np.median(fits) < 0.5:
        log(f"the body model does not match the person well (overlap {np.median(fits):.0%}); the result may be poor")

    v = req["views"]
    source_yaw = bw.around(stage.eye(), skin_on_stage.mean((0, 1)))
    plan = bw.plan(v["per_layer"], v["pitches"], v["span"], source_yaw)
    masks = np.stack([a for a, _ in cut])
    try:
        targets, proposals, framing = bw.cameras(on_stage, skin_on_stage, points, seen, K, masks, plan)
    except ValueError as e:
        raise BadInput("The person cannot be seen well enough for views around them: at least the head and both shoulders "
                       f"must be in the picture. Choose Front for this one. ({e})") from e
    log(f"{framing['input_framing']['label'].replace('_', ' ')}, filmed from {source_yaw:.0f}° (0 = from the front); "
        f"cameras {framing['radius']:.2f} m away")

    crops = bw.source_crops(masks, fps)
    side, lenses = int(req.get("front_side", 2560)), []
    source = np.lib.format.open_memmap(os.path.join(out, "source.npy"), "w+", np.uint8, (n, bw.HEIGHT, bw.WIDTH, 3))
    for i, ((alpha, colours), c) in enumerate(zip(cut, crops)):
        source[i] = crop(pictures[i], (c.top, c.left, c.height, c.width), (bw.HEIGHT, bw.WIDTH))
        lenses.append(_save_front(front, i, alpha, colours, c, side, K))
        progress(0.86 + 0.13 * (i + 1) / n, "saving the person's pictures")
    source.flush()
    np.savez(os.path.join(out, "body.npz"), points=on_stage.astype(np.float32), surface=skin_on_stage.astype(np.float32),
             faces=faces.astype(np.int32), **body_motion.handles(skin_on_stage, faces))
    k = key_frames(n, 1)[0]
    check_picture(os.path.join(out, "body.jpg"), pictures[k], {"points": points[k], "surface": surface[k]}, K, faces, masks[k])
    report.update(people=most, up_from=up_from, up_share=round(share, 3), overlap=round(float(np.median(fits)), 3),
                  outlines_missed=missed, travel_m=round(stage.travel, 2), source_yaw=round(source_yaw, 1),
                  framing=framing["input_framing"]["label"], lens=note, up=stage.R[1].round(5).tolist(),
                  centre=surface.mean((0, 1)).round(4).tolist())
    rig = {
        "mode": req["mode"], "frames": n, "fps": fps, "body_height": estimate_body_height(on_stage, bw.names()),
        "filmed": {"width": w, "height": h, "fov_x": fov, "K": K.tolist(), "w2c": [stage.camera(i).tolist() for i in range(n)]},
        "stage": {"R": stage.R.tolist(), "t": stage.t.tolist(), "offset": stage.offset.tolist(), "follows": bool(stage.follows)},
        "scene_scale": float(np.median(ratios)) if ratios else None,
        "plan": plan.to_dict(), "source_yaw": source_yaw, "framing": framing,
        "targets": [bw.as_record(c) for c in targets], "proposals": [bw.as_record(c) for c in proposals],
        "front": lenses, "report": report}
    with open(os.path.join(out, "rig.json"), "w", encoding="utf-8") as fh:
        json.dump(rig, fh, default=plain)
    emit("result", outputs={"rig": os.path.join(out, "rig.json"), "body": os.path.join(out, "body.npz"),
                            "source": os.path.join(out, "source.npy"), "front_dir": front,
                            "check": os.path.join(out, "body.jpg")},
         frames=n, report=report, vram_peak_mib=vram_peak_mib(torch))


def _overlap(surface, faces, K, mask):
    import body_world as bw
    import matte
    import numpy as np

    k = min(1.0, 512 / max(mask.shape))
    small = mask_at(mask, (round(mask.shape[0] * k), round(mask.shape[1] * k)))
    return matte.overlap(bw.silhouette(surface, faces, np.diag([k, k, 1]) @ K, np.eye(4), *small.shape), small)


def _save_front(folder, i, alpha, colours, box, side, K):
    """The person in the crop, in high resolution: colours (.jpg) and outline (.png). → its size and lens."""
    from dataclasses import replace

    from fdanyone.geometry.crop import transform_intrinsics

    k = min(1.0, side / box.height)
    size = (2 * round(box.height * k / 2), 2 * round(box.width * k / 2))
    where = (box.top, box.left, box.height, box.width)
    save_jpg(os.path.join(folder, f"{i:04d}.jpg"), crop(colours, where, size))
    save_png(os.path.join(folder, f"{i:04d}.png"), crop(alpha[..., None], where, size)[..., 0])
    return {"height": size[0], "width": size[1],
            "K": transform_intrinsics(K, replace(box, output_height=size[0], output_width=size[1])).tolist()}


if __name__ == "__main__":
    run(main)
