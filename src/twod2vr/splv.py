"""The splat files that the workers write, in the app: splat videos (.splv, workers/splv_codec.py) and the splats of a
photo (.npz, workers/splat_io.py). Both modules need NumPy only and are shared with the workers."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np

from .paths import workers_dir
from .scene import INFERRED, Camera, GaussianScene

_shared: dict = {}


def shared(name: str):
    """A module of the workers folder, loaded once (the app and the workers share one implementation)."""
    if name not in _shared:
        spec = importlib.util.spec_from_file_location(f"twod2vr_{name}", workers_dir() / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        _shared[name] = mod
    return _shared[name]


def codec():
    return shared("splv_codec")


def load_splats(path: Path) -> GaussianScene:
    """The splats of a photo as a worker left them, with the photo's camera and where each one comes from."""
    d = shared("splat_io").load(path)
    return GaussianScene(d["means"], d["scales"], d["quats"], d["opacity"], d["colors"], d["provenance"],
                         cameras=[camera_of(d)], metric_scale=True)


def is_splv(path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"SPLV"
    except OSError:
        return False


def camera_of(header: dict) -> Camera:
    """The camera in a file's header."""
    c = header["camera"]
    return Camera(int(c["width"]), int(c["height"]), float(c["fx"]), float(c["fy"]), float(c["cx"]), float(c["cy"]))


def frame_scene(reader, k: int) -> GaussianScene:
    """Frame ``k`` of a splat video as a scene (camera frame of the filming camera, metres)."""
    f = reader.frame(k)
    n, cams = len(f["opacity"]), [camera_of(reader.header)]
    if reader.header.get("start"):
        cams.insert(0, replace(cams[0], c2w=np.array(reader.header["start"], np.float64)))
    return GaussianScene(f["means"], f["scales"], f["quats"], f["opacity"], f["colors"],
                         np.full(n, INFERRED, np.uint8), cameras=cams, metric_scale=True, up=reader.header.get("up"))


def open_reader(path: Path):
    return codec().Reader(path)
