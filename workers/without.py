"""The pictures without their subject (2D2VR 3.0): when another engine rebuilds the person or the object in 3D, the scene
behind is made from these. Runs in 'photo-cu128', as part of front_worker.py.

What the subject hides is taken from other frames when the camera stands still; the rest is a soft continuation of what is
around it. Nothing is invented there: it is meant to be glimpsed behind the subject, not looked at.
"""

import json
import os

import numpy as np

from pictures import read_picture


def carry_on(x, known):
    """x (H,W,C) float with holes where ``known`` (H,W) is False → without holes: averages of what is known, taken from
    as near as possible (push-pull). What is known stays as it is."""
    import cv2

    levels = [(x * known[..., None], known.astype(np.float32))]
    while min(levels[-1][1].shape) > 2 and (levels[-1][1] <= 0).any():
        v, w = levels[-1]
        size = (max(1, (v.shape[1] + 1) // 2), max(1, (v.shape[0] + 1) // 2))
        levels.append(tuple(cv2.resize(a, size, interpolation=cv2.INTER_AREA) for a in (v, w)))
    v, w = levels[-1]
    out = v / np.maximum(w, 1e-6)[..., None] if w.any() else np.zeros_like(v)
    if (w <= 0).any():
        out[w <= 0] = v.sum((0, 1)) / max(1e-6, w.sum())
    for v, w in levels[-2::-1]:
        up = cv2.resize(out, w.shape[::-1], interpolation=cv2.INTER_LINEAR).reshape(v.shape)
        out = np.where(w[..., None] > 0, v / np.maximum(w, 1e-6)[..., None], up)
    return out


class Without:
    """request: {"rig": rig.json, "front_dir"} of body_worker.py, or {"mask": grey PNG of the whole picture}."""

    def __init__(self, request, log=print):
        self.request, self.log, self.plate = request, log, None
        if request.get("rig"):
            with open(request["rig"], encoding="utf-8") as f:
                self.rig = json.load(f)

    def outline(self, i, h, w):
        """How much of each pixel of picture ``i`` at size h x w is the subject (H,W) 0…1."""
        import cv2
        from PIL import Image

        if self.request.get("mask"):
            with Image.open(self.request["mask"]) as im:
                grey = np.array(im.convert("L"), np.float32) / 255
            return cv2.resize(grey, (w, h), interpolation=cv2.INTER_AREA if h < grey.shape[0] else cv2.INTER_LINEAR)
        with Image.open(os.path.join(self.request["front_dir"], f"{i:04d}.png")) as im:
            grey = np.array(im.convert("L"), np.float32) / 255
        film, Kc = self.rig["filmed"], np.array(self.rig["front"][i]["K"])
        K = np.diag([w / film["width"], h / film["height"], 1]) @ np.array(film["K"])
        # from the pixels of the picture to those of the crop: the same rays through two lenses
        s = Kc[0, 0] / K[0, 0]
        shrink = max(1, round(s))
        if shrink > 1:                                      # the crop is finer: averaged first
            grey = cv2.resize(grey, (grey.shape[1] // shrink, grey.shape[0] // shrink), interpolation=cv2.INTER_AREA)
        k = np.array([grey.shape[1] / self.rig["front"][i]["width"], grey.shape[0] / self.rig["front"][i]["height"]])
        A = np.array([[s * k[0], 0, (Kc[0, 2] - s * (K[0, 2] - 0.5)) * k[0] - 0.5], [0, s * k[1], (Kc[1, 2] - s * (K[1, 2] - 0.5)) * k[1] - 0.5]])
        return cv2.warpAffine(grey, A, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)

    def hidden(self, i, h, w):
        """What of picture ``i`` cannot be used for the scene (H,W) bool: the subject and the pixels mixed with it."""
        import cv2

        r = max(2, round(0.006 * max(h, w)))
        return cv2.dilate((self.outline(i, h, w) > 0.02).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0

    def study(self, frames, most=16):
        """Looks at some frames of a clip: with a still camera, what the subject uncovers in some serves for the others."""
        pick = sorted({int(round(v)) for v in np.linspace(0, len(frames) - 1, min(most, len(frames)))})
        shots = [read_picture(frames[i]) for i in pick]
        h, w = shots[0].shape[:2]
        gone = [self.hidden(i, h, w) for i in pick]
        first, moved = shots[0].astype(np.int16), []
        for s, g in zip(shots[1:], gone[1:]):
            free = ~(g | gone[0])
            moved.append(float(np.median(np.abs(s.astype(np.int16) - first).max(2)[free])) if free.sum() > 1000 else 99.0)
        if not moved or max(moved) > 6:
            self.log("the camera moves: what the subject hides is a soft continuation of what is around it" if moved else "one picture only")
            return
        stack = np.ma.masked_array(np.stack(shots), np.repeat(np.stack(gone)[..., None], 3, -1))
        plate = np.ma.median(stack, axis=0)
        self.plate = plate.filled(0).astype(np.float32), ~np.all(np.stack(gone), 0)
        self.log(f"the camera stands still: other frames show {self.plate[1][np.any(np.stack(gone), 0)].mean():.0%} of what the subject hides")

    def picture(self, i, img):
        """(H,W,3) uint8 → the same without the subject, and where it was filled (H,W) bool."""
        h, w = img.shape[:2]
        gone = self.hidden(i, h, w)
        x, known = img.astype(np.float32), ~gone
        if self.plate is not None and self.plate[1].shape == (h, w):
            use = gone & self.plate[1]
            x[use], known = self.plate[0][use], known | use
        if not known.any():
            raise ValueError("the subject fills the whole picture: there is no scene around it")
        return np.where(gone[..., None], carry_on(x, known), img).round().clip(0, 255).astype(np.uint8), ~known
