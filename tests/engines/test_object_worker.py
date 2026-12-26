"""workers/object_worker.py: an imagined object is put where the photo saw it (CPU, with stand-ins for the networks)."""

import math

import body_motion as bm
import front_worker
import gs_render
from imaginary_card import DEV
import matte
import numpy as np
import object_worker as W
import pytest
import splat_io
import torch
from PIL import Image

H, W_ = 150, 200
F = 210.0


def animal(n=1100, seed=0):
    """A red body, a yellow head on one side, a blue tail and dark legs, in a cube with z up."""
    r = np.random.default_rng(seed)
    parts = [((0, 0, 0.02), (0.3, 0.13, 0.12), (0.8, 0.2, 0.15), 0.45), ((0.33, 0, 0.17), (0.11, 0.1, 0.1), (0.95, 0.8, 0.2), 0.2),
             ((-0.36, 0.02, 0.12), (0.1, 0.03, 0.03), (0.15, 0.3, 0.9), 0.1)]
    parts += [((x, y, -0.2), (0.035, 0.035, 0.13), (0.25, 0.2, 0.2), 0.0625) for x in (-0.2, 0.2) for y in (-0.08, 0.08)]
    x, c = [], []
    for centre, radii, colour, share in parts:
        d = r.normal(size=(round(n * share), 3))
        x.append(np.array(centre) + d / np.linalg.norm(d, axis=1, keepdims=True) * np.array(radii))
        c.append(np.tile(colour, (len(d), 1)) * r.uniform(0.85, 1.1, (len(d), 1)))
    x, c = np.concatenate(x), np.concatenate(c).clip(0, 1)
    t = lambda v: torch.tensor(v, dtype=torch.float32)                                              # noqa: E731
    return {"means": t(x), "scales": torch.full((len(x), 3), 0.02), "quats": t(np.tile([1.0, 0, 0, 0], (len(x), 1))), "colors": t(c),
            "opacity": torch.full((len(x),), 0.95)}


def on_card(s):
    return {k: v.to(DEV) for k, v in s.items()}


def taken(s, yaw, pitch, t, unit=1.0):
    """The photo of the object from a place: colours over black, outline, true distances in metres."""
    R = W.looking([yaw], [pitch], DEV, torch)[0]
    K = torch.tensor([[F, 0, W_ / 2], [0, F, H / 2], [0, 0, 1]], device=DEV)
    w2c = torch.eye(4, device=DEV)
    w2c[:3, :3], w2c[:3, 3] = R, torch.tensor(t, device=DEV)
    rgb, cover, depth = gs_render.draw(s["means"], s["quats"], s["scales"], s["opacity"], s["colors"], K, w2c, H, W_, exact=True)
    a = cover.clamp(max=1)
    byte = lambda v: (v * 255).round().clamp(0, 255).byte().numpy()                                 # noqa: E731
    return byte(rgb / a.clamp(min=1e-3)[..., None] * (a > 0)[..., None]), byte(a), torch.where(a > 0.5, depth / a.clamp(min=1e-3), 0).numpy() * unit, R


def angle(a, b):
    return math.degrees(math.acos(max(-1, min(1, (float((a.mT @ b).diagonal().sum()) - 1) / 2))))


@pytest.mark.parametrize("yaw, pitch, t", [(70, 12, (0.1, -0.05, 2.2)), (218, 33, (-0.2, 0.1, 1.8))])
def test_the_place_of_the_camera_is_found(yaw, pitch, t):
    s = on_card(animal())
    rgb, a, _, R = taken(s, yaw, pitch, t)
    torch.manual_seed(0)
    pose = W.Pose(s, rgb, a, [[F, 0, W_ / 2], [0, F, H / 2], [0, 0, 1]], torch)
    R1, t1, first = pose.roughly()
    R1, t1, note, _ = pose.exactly(R1, t1)
    assert angle(R, R1) < 1.5 and np.abs(t1.numpy() - np.array(t)).max() < 0.03, (angle(R, R1), t1)
    assert note["overlap"] > 0.95 and note["db"] > 25 and note["yaw"] % 360 == pytest.approx(yaw, abs=1.5) and note["pitch"] == pytest.approx(pitch, abs=1.5)
    assert first < 0.1


def test_a_guess_of_the_place_is_tried_too(monkeypatch):
    s = on_card(animal())
    rgb, a, _, R = taken(s, 70, 12, (0.1, -0.05, 2.2))
    pose, tried = W.Pose(s, rgb, a, [[F, 0, W_ / 2], [0, F, H / 2], [0, 0, 1]], torch), []

    def improve(R, t, size, steps, s):
        tried.append((R, size))
        return R, t, angle(R, wanted)

    monkeypatch.setattr(pose, "improve", improve)
    wanted = W.looking([200], [-40], DEV, torch)[0]               # nobody would look for it down there
    R1, _, e = pose.roughly((200, -40))
    assert e == pytest.approx(0, abs=0.05) and torch.allclose(R1, wanted, atol=1e-5) and sum(size == 96 for _, size in tried) == 6
    tried.clear()
    wanted = R
    R1, _, e = pose.roughly((200, -40))                             # and a wrong guess does no harm
    assert e < 15 and any(angle(r, R) < 15 for r, size in tried if size == 192)


def test_a_photo_becomes_an_object(tmp_path, monkeypatch):
    s, unit = {k: v.to(DEV) for k, v in animal().items()}, 0.8                                         # 0.8 m is the object's unit
    rgb, a, metres, R = taken(s, 70, 12, (0.1, -0.05, 2.2), unit)
    grass = np.zeros((H, W_, 3), np.uint8) + np.array([60, 140, 50], np.uint8)
    seen = (rgb * (a[..., None] / 255.0) + grass * (1 - a[..., None] / 255.0)).round().astype(np.uint8)
    Image.fromarray(seen).save(tmp_path / "photo.png")
    given = {}

    class Cut:
        def __init__(self, path, device, log=print):
            pass

        def closely(self, picture, near=None):
            other = a.copy()
            other[3:20, 3:30] = 255                                 # something else that stands out, far away
            return (torch.from_numpy(other).float()[None, None] / 255).to(DEV)

    def imagine(req, rgba, judge, device, torch):
        given["rgba"] = rgba
        e, *known = judge(s, {"yaw": 60.0, "pitch": 10.0})
        given["e"] = e
        return {k: torch.cat([v, v]) for k, v in s.items()}, known, {"differences": [0.1], "kept": 1}   # twice as many as were drawn

    fov = math.degrees(2 * math.atan(W_ / 2 / F))
    monkeypatch.setattr(front_worker, "scene_depth", lambda req, img, device, torch: (np.where(metres > 0, metres, np.nan), fov, fov, None))
    monkeypatch.setattr(matte, "Matte", Cut)
    monkeypatch.setattr(W, "imagine", imagine)
    results = []
    monkeypatch.setattr(W, "emit", lambda event, **kw: results.append(kw))
    monkeypatch.setattr(W, "progress", lambda *a: None)
    W.make({"output_dir": str(tmp_path / "out"), "image": str(tmp_path / "photo.png"), "birefnet_path": "", "moge_path": ""}, torch.device(DEV), torch)
    r = results[-1]
    # what the object model saw: the animal alone, with its own colours up to the edge
    rgba = given["rgba"]
    assert rgba.shape[0] < 0.75 * H and rgba.shape[2] == 4
    soft = (rgba[..., 3] > 60) & (rgba[..., 3] < 200)
    assert (rgba[soft][:, 1].astype(int) - rgba[soft][:, 0]).mean() < 10                            # no green rim
    # drawn by the photo's camera it falls on the photo, at the true distance
    b = splat_io.load(r["outputs"]["splats"])
    K = torch.tensor([[F, 0, W_ / 2], [0, F, H / 2], [0, 0, 1]])
    assert r["camera"]["fx"] == pytest.approx(F) and r["count"] == len(b["means"]) == 2 * len(s["means"]) and r["report"]["kept"] == 1 and given["e"] < 0.1
    t = {k: torch.from_numpy(b[k]) for k in ("means", "quats", "scales", "opacity", "colors")}
    out, cover, depth = gs_render.draw(t["means"], t["quats"], t["scales"], t["opacity"], t["colors"], K, torch.eye(4), H, W_, exact=True)
    ok = (cover.numpy() > 0.9) & (a > 230)
    assert matte.overlap(cover.numpy() > 0.5, a > 127) > 0.93
    assert np.abs((depth / cover).numpy()[ok] - metres[ok]).mean() < 0.03 and r["report"]["scale"] == pytest.approx(unit, abs=0.03)
    up = np.array(r["report"]["up"])                                 # its own vertical and its middle, for the viewers
    assert np.degrees(np.arccos(np.clip(up @ R[:, 2].numpy(), -1, 1))) < 1.5
    assert np.allclose(r["report"]["centre"], (b["means"].max(0) + b["means"].min(0)) / 2, atol=0.05)
    # what the photo shows, and what was imagined
    towards = -(torch.from_numpy(b["means"]) - 0).numpy()
    kinds = b["provenance"]
    assert set(np.unique(kinds)) == {splat_io.INFERRED, splat_io.GENERATIVE} and 0.25 < (kinds == splat_io.INFERRED).mean() < 0.75
    near = np.linalg.norm(towards, axis=1)
    assert near[kinds == splat_io.INFERRED].mean() < near[kinds == splat_io.GENERATIVE].mean()
    assert Image.open(r["outputs"]["around"]).size == (1600, 800) and np.array(Image.open(r["outputs"]["mask"]))[3:20, 3:30].max() == 0


def test_moving_the_splats():
    s = {k: v.to(DEV) for k, v in animal(300).items()}
    s["quats"] = torch.nn.functional.normalize(torch.randn(len(s["means"]), 4, device=DEV), dim=1)
    s["scales"] = torch.rand(len(s["means"]), 3, device=DEV) * 0.05 + 0.005
    R, t = W.looking([33], [20], DEV, torch)[0], torch.tensor([0.1, 0.2, 2.0], device=DEV)
    m = W.move(s, R, t, 1.7, torch)
    cov = lambda q, d: gs_render.rotation(q) @ torch.diag_embed(d ** 2) @ gs_render.rotation(q).mT          # noqa: E731
    assert torch.allclose(m["means"], (s["means"] @ R.T + t) * 1.7) and m["colors"] is s["colors"]
    assert torch.allclose(cov(m["quats"], m["scales"]), 1.7 ** 2 * R @ cov(s["quats"], s["scales"]) @ R.T, atol=1e-5)
    assert bm.small_turn


def test_a_photo_without_a_subject(tmp_path, monkeypatch):
    class Cut:
        def __init__(self, path, device, log=print):
            pass

        def closely(self, picture, near=None):
            return torch.zeros(1, 1, *picture.shape[-2:], device=DEV)

    monkeypatch.setattr(matte, "Matte", Cut)
    with pytest.raises(W.BadInput, match="No clear subject"):
        W.cut_out(np.zeros((60, 80, 3), np.uint8), "", torch.device(DEV), torch)
