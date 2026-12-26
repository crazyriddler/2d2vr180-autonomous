"""Splats handed from the engines to the app (2D2VR 3.0): one .npz file. numpy only.

Arrays of N rows: means (3, metres), scales (3, metres, linear), quats (4: w, x, y, z), colors (3, sRGB in [0, 1]),
opacity ([0, 1]), provenance (uint8, as in twod2vr/scene.py: 1 the picture shows it and its depth is predicted, 2 drawn by a
generative model, 3 a continuation of what is around it, not seen; 0 seen from several places, which no engine does yet).
"camera" and "meta" are JSON texts: the camera the picture was taken with (OpenCV, pixels) and free-form notes.
The splats are in that camera's frame: x to the right, y down, z forward, the camera at the origin.
"""

import json
import os

import numpy as np

OBSERVED, INFERRED, GENERATIVE, UNKNOWN = 0, 1, 2, 3
FIELDS = {"means": 3, "scales": 3, "quats": 4, "colors": 3}


def as_numpy(a):
    return a.detach().float().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)


def save(path, splats, camera=None, meta=None):
    """splats: dict with the arrays above (numpy or torch); provenance defaults to inferred. Rows with a value that is
    not a number are dropped. Returns how many were written."""
    s = {k: as_numpy(splats[k]).astype(np.float32).reshape(-1, n) for k, n in FIELDS.items()}
    s["opacity"] = as_numpy(splats["opacity"]).astype(np.float32).reshape(-1)
    n = len(s["means"])
    prov = splats.get("provenance")
    s["provenance"] = np.full(n, INFERRED, np.uint8) if prov is None else as_numpy(prov).astype(np.uint8).reshape(-1)
    if any(len(v) != n for v in s.values()):
        raise ValueError("splat arrays of different lengths: " + ", ".join(f"{k} {len(v)}" for k, v in s.items()))
    good = np.isfinite(s["opacity"])
    for k in FIELDS:
        good &= np.isfinite(s[k]).all(1)
    good &= (s["scales"] > 0).all(1)
    if not good.all():
        s = {k: v[good] for k, v in s.items()}
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, camera=np.array(json.dumps(camera)), meta=np.array(json.dumps(meta or {})), **s)
    os.replace(tmp, path)
    return int(good.sum())


def load(path):
    """-> dict with the arrays, "camera" and "meta"."""
    with np.load(path, allow_pickle=False) as d:
        out = {k: d[k] for k in (*FIELDS, "opacity", "provenance")}
        out["camera"], out["meta"] = json.loads(str(d["camera"])), json.loads(str(d["meta"]))
    return out


def join(*parts):
    """Several sets of splats as one (torch tensors or numpy arrays, not mixed)."""
    first = parts[0]["means"]
    if hasattr(first, "detach"):
        import torch

        cat = torch.cat
    else:
        cat = np.concatenate
    return {k: cat([p[k] for p in parts]) for k in parts[0]}
