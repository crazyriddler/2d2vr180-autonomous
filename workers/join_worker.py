"""A subject and its scene in one file (2D2VR 3.0): the person or the object rebuilt from all sides, standing in the scene that
front_worker.py made without them. NumPy only; runs in 'photo-cu128' without the graphics card.

Both parts are seen from the camera that took the picture, but each has its own idea of how big things are. The subject
stays as it is; the scene is made larger or smaller (about the camera, so its picture does not change) until it is as far
from the subject as the depth model saw it in the original picture.

Request: {"mode": "photo" | "video", "output_dir", "original": original.npz of front_worker.py,
  photo: "subject": npz, "scene": npz (splat_io.py)
  video: "subject", "scene": {"frames_dir", "count", "quant"}, "camera", "frames": how many, "keyframe_interval": 30}
Result, photo: {"outputs": {"splats": joined.npz}, "count", "scene_scale"}
Result, video: {"outputs": {"frames_dir"}, "count", "quant", "scene_scale"}; each frame has the subject's splats first.
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _protocol import emit, log, progress, run  # noqa: E402

CELL = 4                # pixels of the depth map; the nearest splat in each is the subject's surface


def scene_scale(subject, depth, camera):
    """By how much the scene must be multiplied: how far the subject's surface is over how far the picture's depth (h,w)
    puts it; None when they hardly meet. subject: means, opacity; camera: width, height, fx, fy, cx, cy."""
    import numpy as np

    h, w = depth.shape
    sx, sy = w / camera["width"], h / camera["height"]
    x, y, z = subject["means"][(subject["opacity"] > 0.5) & (subject["means"][:, 2] > 0.05)].astype(np.float64).T
    col = np.floor((x / z * camera["fx"] + camera["cx"]) * sx / CELL).astype(int)
    row = np.floor((y / z * camera["fy"] + camera["cy"]) * sy / CELL).astype(int)
    rows, cols = h // CELL, w // CELL
    ok = (col >= 0) & (row >= 0) & (col < cols) & (row < rows)
    near = np.full((rows, cols), np.inf)
    np.minimum.at(near, (row[ok], col[ok]), z[ok])
    d = depth[CELL // 2:rows * CELL:CELL, CELL // 2:cols * CELL:CELL]
    use = np.isfinite(near) & np.isfinite(d) & (np.nan_to_num(d) > 0)
    return float(np.median(near[use] / d[use])) if use.sum() >= 25 else None


def settle(found):
    """One factor from those of some frames."""
    import numpy as np

    found = [f for f in found if f]
    if not found:
        log("the subject hardly appears in the depth map; the scene keeps its own size")
        return 1.0
    k = float(np.median(found))
    log(f"the scene's size ×{k:.3f} to stand around the subject")
    return k


def photo(req):
    import numpy as np
    import splat_io

    subject, scene = splat_io.load(req["subject"]), splat_io.load(req["scene"])
    with np.load(req["original"]) as d:
        k = settle([scene_scale(subject, d["depth"][0], subject["camera"])])
    arrays = (*splat_io.FIELDS, "opacity", "provenance")
    behind = dict({a: scene[a] for a in arrays}, means=scene["means"] * k, scales=scene["scales"] * k)
    path = os.path.join(req["output_dir"], "joined.npz")
    n = splat_io.save(path, splat_io.join({a: subject[a] for a in arrays}, behind), subject["camera"],
                      {"subject": subject["meta"], "scene": scene["meta"], "scene_scale": k})
    progress(1.0, "done")
    emit("result", outputs={"splats": path}, count=n, scene_scale=k)


class Clip:
    """Frames on disk as front_worker.FrameWriter leaves them, read one after the other."""

    def __init__(self, part):
        import splv_codec

        self.codec, self.part, self.prev = splv_codec, part, None

    def __call__(self, i):
        path = os.path.join(self.part["frames_dir"], f"{i:06d}.bin")
        with open(path, "rb") as f, open(path + ".json", encoding="utf-8") as g:
            data, key = f.read(), json.load(g)["key"]
        self.prev = self.codec.decode_frame(data, self.part["count"], None if key else self.prev)
        return self.prev


def farther(arr, k, quant, codec, other=None):
    """Quantized splats k times as far and as large: only their log depth changes. ``other``: their own ranges, if different."""
    import numpy as np

    if other is not None and other != quant:
        s = codec.dequantize(arr, other)
        arr = codec.quantize(*(s[a] for a in ("means", "scales", "quats", "colors", "opacity")), quant)
    lo, hi = quant["logz"]
    z = arr["z"].astype(np.int64) + round(math.log(k) / (hi - lo) * 65535)
    return dict(arr, z=np.clip(z, 0, 65535).astype(np.uint16))


def video(req):
    import numpy as np
    import splv_codec as codec
    from front_worker import FrameWriter

    n, every = int(req["frames"]), int(req.get("keyframe_interval", 30))
    subject, scene, quant = req["subject"], req["scene"], req["subject"]["quant"]
    with np.load(req["original"]) as d:
        shown = dict(zip(d["frames"].tolist(), d["depth"]))
    progress(0.0, "putting the subject into its scene")
    found, read = [], Clip(subject)
    for i in range(max(shown) + 1):
        arr = read(i)
        if i in shown:
            found.append(scene_scale(codec.dequantize(arr, quant), shown[i], req["camera"]))
        progress(0.2 * (i + 1) / n, "putting the subject into its scene")
    k = settle(found)
    folder = os.path.join(req["output_dir"], "frames")
    os.makedirs(folder, exist_ok=True)
    writer, ahead, behind = FrameWriter(folder, quant), Clip(subject), Clip(scene)
    try:
        for i in range(n):
            a, b = ahead(i), farther(behind(i), k, quant, codec, scene["quant"])
            writer.put(i, {f: np.concatenate([a[f], b[f]]) for f, _ in codec.FIELDS}, i % every == 0, {})
            progress(0.2 + 0.79 * (i + 1) / n, f"putting the subject into its scene, frame {i + 1} of {n}")
    finally:
        writer.close()
    emit("result", outputs={"frames_dir": folder}, count=subject["count"] + scene["count"], quant=quant, scene_scale=k)


def main(req):
    os.makedirs(req["output_dir"], exist_ok=True)
    (video if req["mode"] == "video" else photo)(req)


if __name__ == "__main__":
    run(main)
