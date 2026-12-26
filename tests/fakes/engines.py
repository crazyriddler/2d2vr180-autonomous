"""TEST-ONLY stand-ins for the workers of the engines (workers/*_worker.py). They speak the real protocol and write the same
files, but the "networks" are a few lines of NumPy: a small world made from the picture itself. conftest.py puts them in the
place of the real workers, so that a whole job (processes, progress, files, errors, cancelling) runs without a graphics card.
tests/unit/test_contract.py checks that they ask for and return the same things as the real ones. Never shipped.

Environment variables that make something happen:
  FAKE_FAIL "stage=code"            that stage fails with that code ("*" = any stage)
  FAKE_OOM "stage=key:value"        out of memory while the request's key is above the value (or true)
  FAKE_VIDEO_OOM_AT "k"             front videos: out of memory after k frames while the people's models are on
  FAKE_DELAY seconds                every stage, or every frame of a front video, takes that long
  FAKE_VIEWS_BAD "33" | "all"       the views cannot be used (with that clip length, or ever)
"""

import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "workers"))
from _protocol import BadInput, emit, log, progress, run  # noqa: E402

DELAY = float(os.environ.get("FAKE_DELAY", "0"))


def fail(code, message="simulated failure"):
    emit("error", code=code, message=message)
    sys.exit(1)


def camera_for(w, h, fov=None):
    import numpy as np

    f = w / 2 / np.tan(np.radians(fov) / 2) if fov else 0.9 * w
    return {"width": w, "height": h, "fx": float(f), "fy": float(f), "cx": w / 2, "cy": h / 2}


def world(img, cam, distance=2.0):
    """Every pixel as a splat; dark ones are farther."""
    import numpy as np

    h, w = img.shape[:2]
    z = distance + (1 - img.mean(-1) / 255.0)
    ys, xs = np.mgrid[0:h, 0:w]
    k = w / cam["width"]
    means = np.stack([(xs + 0.5 - cam["cx"] * k) / (cam["fx"] * k) * z, (ys + 0.5 - cam["cy"] * k) / (cam["fy"] * k) * z, z], -1)
    n = h * w
    return {"means": means.reshape(-1, 3), "scales": np.repeat((z.reshape(-1, 1) / (cam["fx"] * k)) * 0.7, 3, 1),
            "quats": np.tile([1.0, 0, 0, 0], (n, 1)), "colors": img.reshape(-1, 3) / 255.0, "opacity": np.full(n, 0.95)}, z


def read(path, side=None):
    import numpy as np
    from PIL import Image

    im = Image.open(path).convert("RGB")
    if side and max(im.size) > side:
        im.thumbnail((side, side))
    return np.asarray(im)


def picture(path, img):
    from PIL import Image

    Image.fromarray(img).save(path)


def middle(shape):
    """Where the subject is: the middle of the picture."""
    import numpy as np

    m = np.zeros(shape[:2], bool)
    m[shape[0] // 4: 3 * shape[0] // 4, shape[1] // 3: 2 * shape[1] // 3] = True
    return m


# ------------------------------------------------------------------------------------------------- front and scene

def front(req):
    (front_video if req["mode"] == "video" else front_photo)(req)


def front_photo(req):
    import numpy as np
    import splat_io

    out, img = req["output_dir"], read(req["image"])
    cam = camera_for(img.shape[1], img.shape[0], req.get("fov_x"))
    s, z = world(img, cam)
    kinds = np.full(len(s["means"]), splat_io.INFERRED, np.uint8)
    kinds[: len(kinds) // 20] = splat_io.UNKNOWN
    outputs = {"splats": os.path.join(out, "front.npz"), "relief": os.path.join(out, "relief.png")}
    report = {"grid": [img.shape[0], img.shape[1]], "splats": int((kinds == 1).sum()), "hidden": int((kinds == 3).sum()), "people": 1,
              "lens": {"exif_deg": req.get("fov_x"), "models_deg": {"MoGe": 60.0}, "used_deg": req.get("fov_x") or 60.0, "note": "EXIF"}}
    n = splat_io.save(outputs["splats"], dict(s, provenance=kinds), cam, report)
    picture(outputs["relief"], img)
    if req.get("without"):
        outputs["original"] = os.path.join(out, "original.npz")
        np.savez(outputs["original"], frames=[0], depth=np.where(middle(img.shape), 1.0, z)[None].astype(np.float32))
    emit("result", outputs=outputs, camera=cam, count=n, report=report, vram_peak_mib=5000)


def front_video(req):
    import numpy as np
    import splv_codec as codec
    from front_worker import FrameWriter, first_missing

    frames, out = req["frames"], req["output_dir"]
    folder = os.path.join(out, "frames")
    os.makedirs(folder, exist_ok=True)
    img = read(frames[0])
    h, w = img.shape[:2]
    cam, oom = camera_for(w, h, req.get("fov_x")), int(os.environ.get("FAKE_VIDEO_OOM_AT", "-1"))
    fov = [float(np.degrees(2 * np.arctan(x / 2 / cam["fx"]))) for x in (w, h)]
    quant, writer = codec.default_quant(*fov), None
    begin = first_missing(folder, len(frames))
    writer = FrameWriter(folder, quant)
    try:
        for i in range(begin, len(frames)):
            if req.get("human_seg") and 0 <= oom <= i:
                fail("oom", "CUDA out of memory (simulated)")
            time.sleep(DELAY)
            s, z = world(read(frames[i]), cam)
            writer.add(i, [s[k].astype(np.float32) for k in ("means", "scales", "quats", "colors", "opacity")],
                       i % req["keyframe_interval"] == 0 or i == begin, {})
            progress((i + 1) / len(frames), f"frame {i + 1} of {len(frames)}")
    finally:
        writer.close()
    outputs = {"frames_dir": folder, "meta": os.path.join(out, "video_meta.json"), "relief": os.path.join(out, "relief.png")}
    picture(outputs["relief"], img)
    if req.get("without"):
        outputs["original"] = os.path.join(out, "original.npz")
        np.savez(outputs["original"], frames=[0], depth=np.where(middle(img.shape), 1.0, z)[None].astype(np.float32))
    emit("result", outputs=outputs, frames=len(frames), count=h * w, camera=cam, quant=quant, scale=1.0, scale_from="MoGe-3", fov_x=fov[0],
         grid=[h, w], vram_peak_mib=6000)


# ------------------------------------------------------------------------------------------------------- a person

def body(req):
    import numpy as np

    pictures, out = req["frames"] if req["mode"] == "video" else [req["image"]], req["output_dir"]
    img = read(pictures[0])
    if img.mean() < 20:
        raise BadInput("Nobody was found in the picture (choose Front, or another picture).", "no_person")
    cam = camera_for(img.shape[1], img.shape[0], req.get("fov_x"))
    made = {k: os.path.join(out, v) for k, v in {"rig": "rig.json", "body": "body.npz", "source": "source.npy", "front_dir": "front",
                                                 "check": "body.jpg"}.items()}
    os.makedirs(made["front_dir"], exist_ok=True)
    np.savez(made["body"], points=np.zeros((len(pictures), 40, 3)))
    np.save(made["source"], np.zeros((8, 8), np.uint8))
    for i, p in enumerate(pictures):
        picture(os.path.join(made["front_dir"], f"{i:04d}.jpg"), read(p))
    picture(made["check"], img)
    fov = float(np.degrees(2 * np.arctan(img.shape[1] / 2 / cam["fx"])))
    report = {"people": 2 if img.mean() > 200 else 1, "up_from": "the picture", "overlap": 0.9, "outlines_missed": 0, "travel_m": 0.0,
              "source_yaw": 3.0, "framing": "full body", "lens": "EXIF", "up": [0.0, -0.96, 0.28], "centre": [0.6, 0.1, 1.2]}
    with open(made["rig"], "w", encoding="utf-8") as f:
        json.dump({"mode": req["mode"], "frames": len(pictures), "filmed": {"width": cam["width"], "height": cam["height"], "fov_x": fov},
                   "camera": cam, "plan": req["views"], "pictures": pictures}, f)
    emit("result", outputs=made, frames=len(pictures), report=report, vram_peak_mib=9000)


def views(req):
    import numpy as np

    with open(req["rig"], encoding="utf-8") as f:
        rig = json.load(f)
    out, count = req["output_dir"], rig["plan"]["per_layer"] * len(rig["plan"]["pitches"])
    bad = os.environ.get("FAKE_VIEWS_BAD") in ("all", str(req["clip"]))
    folder, relief = os.path.join(out, "views"), os.path.join(out, "relief")
    for v in range(count):
        os.makedirs(os.path.join(folder, f"{v:02d}"), exist_ok=True)
        picture(os.path.join(folder, f"{v:02d}", "0000.jpg"), np.full((16, 9, 3), 10 * v % 255, np.uint8))
    if req.get("human_pointmap") and not bad:
        os.makedirs(relief, exist_ok=True)
        np.save(os.path.join(relief, "0000.npy"), np.zeros((4, 4)))
    report = {"good_views": 1 if bad else count - 1, "covered": 0.95, "overlap": 0.9, "still_photo_moved": None, "clip": req["clip"]}
    outputs = {"views_dir": folder, "views": os.path.join(out, "views.json"),
               "relief_dir": relief if os.path.isdir(relief) else None, "sheet": os.path.join(out, "views.jpg")}
    with open(outputs["views"], "w", encoding="utf-8") as f:
        json.dump({"frames": rig["frames"], "views": [], "usable": not bad, "report": report}, f)
    picture(outputs["sheet"], np.full((40, 90, 3), 200, np.uint8))
    emit("result", outputs=outputs, views=count, frames=rig["frames"], usable=not bad, report=report, vram_peak_mib=14000)


def learn(req):
    """The person: the middle of the picture at 1.2 m, half of it filmed and half (behind) drawn."""
    import numpy as np
    import splat_io
    import splv_codec as codec
    from front_worker import FrameWriter

    with open(req["rig"], encoding="utf-8") as f:
        rig = json.load(f)
    out, cam = req["output_dir"], rig["camera"]
    around = os.path.join(out, "around.jpg")
    picture(around, np.full((60, 200, 3), 230, np.uint8))
    report = {"steps": req["steps"], "minutes": 0.1, "engine": "fake", "views_used": 11, "unconfirmed": 0.01, "removed": 0, "closed": 0,
              "relief": 3, "front_db": 27.0, "views_db": 22.0}

    def person(path):
        img = read(path)
        s, _ = world(img, cam, 1.2)
        where = middle(img.shape).ravel()
        s = {k: v[where] for k, v in s.items()}
        back = dict(s, means=s["means"] + [0, 0, 0.3])
        kinds = np.repeat([splat_io.INFERRED, splat_io.GENERATIVE], len(s["means"])).astype(np.uint8)
        return dict(splat_io.join(s, back), provenance=kinds)

    if rig["mode"] == "photo":
        path = os.path.join(out, "person.npz")
        n = splat_io.save(path, person(rig["pictures"][0]), cam, {"report": report})
        emit("result", outputs={"splats": path, "around": around}, camera=cam, count=n, report=report, vram_peak_mib=8000)
        return
    folder, n = os.path.join(out, "frames"), rig["frames"]
    os.makedirs(folder, exist_ok=True)
    quant = codec.default_quant(rig["filmed"]["fov_x"], 60)
    writer = FrameWriter(folder, quant)
    for i, p in enumerate(rig["pictures"]):
        s = person(p)
        writer.add(i, [s[k].astype(np.float32) for k in ("means", "scales", "quats", "colors", "opacity")], i % req["keyframe_interval"] == 0, {})
        progress((i + 1) / n, f"writing frame {i + 1} of {n}")
    writer.close()
    kinds, meta = os.path.join(out, "provenance.npy"), os.path.join(out, "video_meta.json")
    np.save(kinds, s["provenance"])
    emit("result", outputs={"frames_dir": folder, "meta": meta, "around": around, "provenance": kinds}, frames=n, quant=quant,
         fov_x=rig["filmed"]["fov_x"], camera=cam, count=len(s["means"]), report=report, vram_peak_mib=8000)


# ------------------------------------------------------------------------------------------------- objects, the fit

def thing(req):
    import numpy as np
    import splat_io

    out, img = req["output_dir"], read(req["image"])
    if img.std() < 1:
        raise BadInput("No clear subject was found in the photo. Try another photo, or choose Front.")
    cam = camera_for(img.shape[1], img.shape[0], req.get("fov_x"))
    s, _ = world(img, cam, 1.5)
    where = middle(img.shape)
    s = {k: v[where.ravel()] for k, v in s.items()}
    kinds = np.full(len(s["means"]), splat_io.GENERATIVE, np.uint8)
    kinds[::2] = splat_io.INFERRED
    outputs = {"splats": os.path.join(out, "object.npz"), "mask": os.path.join(out, "mask.png"), "around": os.path.join(out, "around.jpg")}
    report = {"overlap": 0.93, "db": 24.0, "yaw": 0.0, "pitch": 5.0, "scale": 0.4, "cut_by": [], "up": [0.0, -0.8, -0.6], "centre": [0.0, 0.0, 1.5],
              "fov_x": round(float(np.degrees(2 * np.arctan(img.shape[1] / 2 / cam["fx"]))), 2)}
    n = splat_io.save(outputs["splats"], dict(s, provenance=kinds), cam, report)
    picture(outputs["mask"], (where * 255).astype(np.uint8))
    picture(outputs["around"], np.full((60, 200, 3), 230, np.uint8))
    emit("result", outputs=outputs, camera=cam, count=n, report=report, vram_peak_mib=7000)


def fit(req):
    import splat_io

    made = splat_io.load(req["splats"])
    cam, meta = made.pop("camera"), made.pop("meta")
    splat_io.save(req["out"], dict(made, opacity=made["opacity"] * 0.99), cam, dict(meta, fit={}))
    emit("result", outputs={"splats": req["out"]}, stats={"db_before": 24.0, "db_after": 29.5, "learned": len(made["means"]),
                                                          "steps": req["steps"], "size": [req["side"], req["side"]]}, vram_peak_mib=4000)


def draw(req):
    """render_worker.py with the app's own simple renderer."""
    import numpy as np

    sys.path.insert(0, os.path.join(REPO, "src"))
    from twod2vr.render import render_pinhole
    from twod2vr.scene import read_gaussian_ply

    sc = read_gaussian_ply(req["ply"])
    os.makedirs(req["out_dir"], exist_ok=True)
    for i, v in enumerate(req["views"]):
        r = render_pinhole(sc, np.array(v["c2w"]), v["width"], v["height"], v["fx"], v["fy"], v["cx"], v["cy"], crack_fill=False)
        np.savez(os.path.join(req["out_dir"], f"view_{i:06d}.npz"), rgb=r.rgb, alpha=r.covered.astype(np.float16),
                 depth=np.where(np.isfinite(r.depth), r.depth, 0).astype(np.float16))
    emit("result", outputs=len(req["views"]), vram_peak_mib=None)


STAGES = {"front": front, "scene": front, "body": body, "views": views, "learn": learn, "object": thing, "fit": fit, "sheet": draw}


def start(stage):
    def main(req):
        emit("env", torch=None, cuda="12.8", cuda_available=True, device="fake")
        where, _, code = os.environ.get("FAKE_FAIL", "").partition("=")
        if where in (stage, "*"):
            fail(code)
        where, _, limit = os.environ.get("FAKE_OOM", "").partition("=")
        if where == stage:
            key, _, most = limit.partition(":")
            if float(req.get(key) or 0) > float(most):
                fail("oom", "CUDA out of memory (simulated)")
        if req.get("mode") != "video":
            time.sleep(DELAY)
        if "output_dir" in req:
            os.makedirs(req["output_dir"], exist_ok=True)
        progress(0.05, f"fake {stage}")
        STAGES[stage](req)
        log(f"fake {stage} done")

    run(main)
