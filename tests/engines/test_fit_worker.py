"""workers/fit_worker.py: soft splats become as sharp as their photo, and only those the photo shows change."""

import fit_worker as W
from imaginary_card import DEV
import numpy as np
import pictures
import pytest
import splat_io
import torch
from PIL import Image

CAMERA = {"width": 120, "height": 90, "fx": 100.0, "fy": 100.0, "cx": 60.0, "cy": 45.0}


def photo():
    """Stripes and a disc."""
    y, x = np.mgrid[0:90, 0:120]
    img = np.where(((x // 5 + y // 9) % 2 == 0)[..., None], [220, 60, 40], [30, 90, 200])
    return np.where((np.hypot(x - 80, y - 40) < 18)[..., None], [240, 230, 80], img).astype(np.uint8)


def wall(img, step=2, soft=2.0, z=2.0):
    """One splat every ``step`` pixels on a wall, too wide and with the colours of a blurred photo."""
    small = np.asarray(Image.fromarray(img).resize((120 // 12, 90 // 9), Image.BOX).resize((120, 90), Image.BILINEAR)) / 255.0
    v, u = np.mgrid[step // 2:90:step, step // 2:120:step].reshape(2, -1)
    n = len(u)
    return {"means": np.stack([(u + 0.5 - 60) / 100 * z, (v + 0.5 - 45) / 100 * z, np.full(n, z)], 1), "scales": np.full((n, 3), soft * step / 2 / 100 * z * 0.6),
            "quats": np.tile([1.0, 0, 0, 0], (n, 1)), "colors": small[v, u], "opacity": np.full(n, 0.9)}


@pytest.fixture
def results(monkeypatch):
    out = []
    monkeypatch.setattr(W, "emit", lambda event, **kw: out.append(kw))
    monkeypatch.setattr(W, "progress", lambda *a: None)
    return out


def test_the_photo_is_matched_and_the_hidden_part_left_alone(tmp_path, results):
    img = photo()
    Image.fromarray(img).save(tmp_path / "photo.png")
    front, behind = wall(img), wall(img, z=3.0)
    behind["provenance"] = np.full(len(behind["means"]), splat_io.INFERRED)
    front["provenance"] = np.full(len(front["means"]), splat_io.OBSERVED)
    both = splat_io.join(front, behind)
    splat_io.save(tmp_path / "in.npz", both, CAMERA, {"about": "a wall"})
    W.make({"splats": str(tmp_path / "in.npz"), "out": str(tmp_path / "out.npz"), "image": str(tmp_path / "photo.png"), "steps": 120, "pixels": 4000},
           torch.device(DEV), torch)
    st = results[-1]["stats"]
    assert st["db_after"] > st["db_before"] + 5 and st["size"] == [120, 90]
    a, b = splat_io.load(tmp_path / "in.npz"), splat_io.load(results[-1]["outputs"]["splats"])
    n = len(front["means"])
    assert (a["means"] == b["means"]).all() and (a["quats"] == b["quats"]).all() and (a["provenance"] == b["provenance"]).all()
    assert b["meta"]["about"] == "a wall" and b["meta"]["fit"] == st and b["camera"] == CAMERA
    # the wall behind is as it was; the one in front is sharper, and no size changed more than allowed
    for k in ("colors", "opacity", "scales"):
        assert np.abs(a[k][n:] - b[k][n:]).max() < 1e-4, k
    assert np.abs(a["colors"][:n] - b["colors"][:n]).mean() > 0.05
    assert np.abs(np.log(b["scales"] / a["scales"])).max() <= W.MOST + 1e-4


def test_only_the_subject_counts(tmp_path, results):
    img = photo()
    y, x = np.mgrid[0:90, 0:120]
    disc = (np.hypot(x - 80, y - 40) < 18)
    Image.fromarray(img).save(tmp_path / "photo.png")
    pictures.save_png(str(tmp_path / "mask.png"), disc.astype(np.uint8) * 255)
    s = wall(img)
    u, v = s["means"][:, 0] * 50 + 60, s["means"][:, 1] * 50 + 45
    near = np.hypot(u - 80, v - 40) < 24                       # the object made for the disc sticks out of it a little
    splat_io.save(tmp_path / "in.npz", {k: a[near] for k, a in s.items()}, CAMERA)
    W.make({"splats": str(tmp_path / "in.npz"), "out": str(tmp_path / "out.npz"), "image": str(tmp_path / "photo.png"), "mask": str(tmp_path / "mask.png"),
            "steps": 80}, torch.device(DEV), torch)
    b = splat_io.load(tmp_path / "out.npz")
    r = np.hypot(b["means"][:, 0] * 50 + 60 - 80, b["means"][:, 1] * 50 + 45 - 40)
    assert np.abs(b["colors"][r < 12] - np.array([240, 230, 80]) / 255).mean() < 0.05
    assert b["opacity"][r > 21].mean() < 0.6 < 0.85 < b["opacity"][r < 15].mean()


def test_a_fit_that_does_not_help_leaves_the_splats(tmp_path, results):
    """With no steps at all: what a single step does depends on how a computer orders splats at the same distance."""
    Image.fromarray(photo()).save(tmp_path / "photo.png")
    splat_io.save(tmp_path / "in.npz", wall(photo()), CAMERA)
    W.make({"splats": str(tmp_path / "in.npz"), "out": str(tmp_path / "out.npz"), "image": str(tmp_path / "photo.png"), "steps": 0}, torch.device(DEV), torch)
    assert results[-1]["stats"]["db_after"] == results[-1]["stats"]["db_before"]
    assert results[-1]["outputs"]["splats"] is None and not (tmp_path / "out.npz").exists()


def test_the_pieces_cover_the_photo():
    import random

    p = W.Photo(np.zeros((900, 1400, 3), np.uint8), None, {"width": 1400, "height": 900, "fx": 1, "fy": 1, "cx": 0, "cy": 0}, 2560, DEV, torch)
    for seed in range(5):
        seen = np.zeros((900, 1400), int)
        for t, b, le, r in p.windows(250_000, random.Random(seed)):
            seen[t:b, le:r] += 1
            assert (b - t) * (r - le) <= 260_000
        assert (seen <= 1).all() and (seen == 1).mean() > 0.95
