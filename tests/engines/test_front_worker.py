"""workers/front_worker.py from the picture to the file, with stand-ins for the two big networks (CPU)."""

import json
import math
import os

import numpy as np
import pytest
import torch
from PIL import Image

import front_worker as fw
import infinisplat_net as isn
import splat_io
import splv_codec as codec

H, W, FOV = 216, 320, 60.0
F_PX = W / 2 / math.tan(math.radians(FOV) / 2)


def world(h, w, shift=0.0):
    """Depth (metres) and picture of a ball 2 m away in front of a wall at 4 m, at any size."""
    y, x = np.mgrid[0:h, 0:w]
    x, y = (x + 0.5) / w * W, (y + 0.5) / h * H
    r2 = ((x - 160 - shift) / 50) ** 2 + ((y - 110) / 70) ** 2
    ball = r2 < 1
    z = np.where(ball, 2 - 0.3 * np.sqrt(np.clip(1 - r2, 0, None)), 4.0)
    rgb = np.stack([np.where(ball, 0.8, 0.2), np.where(ball, 0.5, 0.4 + 0.2 * np.sin(x / 11)),
                    np.where(ball, 0.3, 0.7)], -1)
    return z, (rgb * 255).round().astype(np.uint8)


class FakeMoge:
    """Measures the picture's own world: finds the ball in the picture, so it also works for a video."""

    def __init__(self, wobble=0.0):
        self.calls, self.wobble = [], wobble

    def infer(self, t, resolution_level, fov_x, use_fp16, refine_steps):
        self.calls.append({"level": resolution_level, "fov": fov_x, "size": tuple(t.shape[1:])})
        h, w = t.shape[1:]
        red = (t[0] > 0.5).float()
        cx = float((red.sum(0) * (torch.arange(w) + 0.5)).sum() / red.sum().clamp(min=1)) / w * W
        z = torch.from_numpy(world(h, w, cx - 160)[0]).float() * (1 + self.wobble * math.sin(len(self.calls) * 2.0))
        f = 0.5 / math.tan(math.radians(fov_x or 57.0) / 2)
        mask = torch.ones(h, w, dtype=torch.bool)
        mask[:1] = False
        return {"depth": z, "mask": mask, "intrinsics": torch.tensor([[f, 0, 0.5], [0, f * w / h, 0.5], [0, 0, 1]])}


class FakeNet:
    """InfiniSplat's interface: a depth with the right relief but the wrong overall size, neutral splats."""

    def __init__(self):
        self.depth = self.image = self.head = self
        self.inputs = []

    def encode(self, image, xy=None, depth=None):
        self.inputs.append(tuple(image.shape))
        return {"image": image}

    def query(self, feats, yx, batch=0, far=300.0):
        rgb = torch.nn.functional.grid_sample(feats["image"], yx.flip(-1)[None, None], align_corners=False)[0, :, 0]
        if far is None:
            return torch.zeros(len(yx), 14)
        red = rgb[0] > 0.5
        x, y = (yx[:, 1] + 1) / 2 * W, (yx[:, 0] + 1) / 2 * H
        cx = x[red].mean() if red.any() else 160.0
        r2 = ((x - cx) / 50) ** 2 + ((y - 110) / 70) ** 2
        return 1.3 * torch.where(red, 2 - 0.3 * torch.sqrt((1 - r2).clamp(min=0)), torch.tensor(4.0))


class FakeHead:
    def query(self, feats, yx, batch=0):
        raw = torch.zeros(len(yx), 14)
        raw[:, 13] = 2.0
        return raw


@pytest.fixture
def engine(monkeypatch, tmp_path, capsys):
    moge, net = FakeMoge(), FakeNet()
    net.head = FakeHead()
    monkeypatch.setattr(fw, "load_moge", lambda path, device: moge)
    monkeypatch.setattr(fw, "load_network", lambda path, device: net)
    monkeypatch.setattr(isn, "NET_H", 144)
    monkeypatch.setattr(isn, "NET_W", 192)

    def go(**req):
        base = {"output_dir": str(tmp_path / "out"), "moge_path": "m", "infinisplat_path": "i", "human_seg": None,
                "human_pointmap": None, "fov_x": FOV, "allow_cpu": True}
        fw.main({**base, **req})
        ev = [json.loads(line[len("@@2D2VR "):]) for line in capsys.readouterr().out.splitlines()
              if line.startswith("@@2D2VR ")]
        return ev[-1], ev
    go.moge, go.net, go.dir = moge, net, tmp_path
    return go


def render(sp, f, h, w):
    """Splats as points: the nearest one of each pixel -> (depth, colour) with NaN where there is none."""
    m = sp["means"]
    u = np.floor(m[:, 0] / m[:, 2] * f + w / 2).astype(int)
    v = np.floor(m[:, 1] / m[:, 2] * f + h / 2).astype(int)
    ok = (u >= 0) & (v >= 0) & (u < w) & (v < h) & (sp["opacity"] > 0.1)
    order = np.argsort(-m[ok, 2])
    z, c = np.full((h, w), np.nan), np.full((h, w, 3), np.nan)
    z[v[ok][order], u[ok][order]] = m[ok, 2][order]
    c[v[ok][order], u[ok][order]] = sp["colors"][ok][order]
    return z, c


def test_a_photo_becomes_splats_on_what_it_shows(engine):
    truth, pic = world(H, W)
    Image.fromarray(pic).save(engine.dir / "photo.png")
    res, events = engine(mode="photo", image=str(engine.dir / "photo.png"), grid=H * W, budget=60_000, passes=3)
    assert res["event"] == "result" and res["count"] > 55_000
    assert [c["level"] for c in engine.moge.calls] == [9, 9, 9, 7]            # the lens check, then three passes
    assert engine.net.inputs == [(1, 3, 144, 192)] * 2
    sp = splat_io.load(res["outputs"]["splats"])
    cam = sp["camera"]
    assert (cam["width"], cam["height"]) == (W, H) and cam["fx"] == pytest.approx(F_PX, rel=1e-3)
    seen = {k: v[sp["provenance"] == splat_io.OBSERVED] for k, v in sp.items() if isinstance(v, np.ndarray)}
    z, c = render(seen, F_PX, H, W)
    got = np.isfinite(z)
    assert got.mean() > 0.55                                                # 60,000 of 69,120 pixels asked for
    inner = got & (np.abs(np.gradient(truth)[0]) + np.abs(np.gradient(truth)[1]) < 0.05)
    assert np.nanpercentile(np.abs(z / truth - 1)[inner], 95) < 0.02         # metres, in spite of the network's 1.3
    assert np.nanmean(np.abs(c - pic / 255)[inner]) < 0.03
    between = (seen["means"][:, 2] > 2.2) & (seen["means"][:, 2] < 3.6)
    assert between.mean() < 1e-3                                            # nothing floats between ball and wall
    # the hidden strip: the wall, behind the ball's outline
    hid = {k: v[sp["provenance"] == splat_io.INFERRED] for k, v in sp.items() if isinstance(v, np.ndarray)}
    assert 500 < len(hid["means"]) == res["report"]["hidden"]
    assert np.abs(hid["means"][:, 2] - 4).max() < 0.15 and hid["colors"][:, 0].max() < 0.4
    # from 10 cm to the side the gap beside the ball is closed by it
    side = {k: v.copy() for k, v in sp.items() if isinstance(v, np.ndarray)}
    side["means"][:, 0] -= 0.10
    alone = {k: v[sp["provenance"] == splat_io.OBSERVED] for k, v in side.items()}
    gap = lambda s: np.isnan(render(s, F_PX / 2, H // 2, W // 2)[0][50:60, 98:101])     # noqa: E731
    assert gap(alone).mean() > 0.9 and gap(side).sum() == 0
    assert Image.open(res["outputs"]["relief"]).size[0] > 600
    assert res["report"]["lens"]["used_deg"] == FOV and res["report"]["scale"] == 1.0


def test_an_upright_photo_goes_in_upright(engine):
    pic = world(H, W)[1].transpose(1, 0, 2)
    Image.fromarray(pic).save(engine.dir / "photo.png")
    engine(mode="photo", image=str(engine.dir / "photo.png"), grid=20_000, budget=10_000, passes=1, fov_x=None)
    assert engine.net.inputs[0] == (1, 3, 192, 144)
    assert len(engine.moge.calls) == 1                                      # no EXIF, one pass: nothing is repeated


def make_video(folder, n=8, move=3.0):
    paths = []
    for i in range(n):
        p = folder / f"frame_{i:06d}.png"
        Image.fromarray(world(H, W, move * max(0, i - 3))[1]).save(p)        # still, then it moves
        paths.append(str(p))
    return paths


def read_frames(res, n):
    folder, prev, out, sizes, keys = res["outputs"]["frames_dir"], None, [], [], []
    for i in range(n):
        data = open(f"{folder}/{i:06d}.bin", "rb").read()
        note = json.load(open(f"{folder}/{i:06d}.bin.json"))
        prev = codec.decode_frame(data, res["count"], None if note["key"] else prev)
        out.append(codec.dequantize(prev, res["quant"]))
        sizes.append(len(data))
        keys.append(note["key"])
    return out, sizes, keys


def test_a_video_keeps_the_same_splats_and_does_not_breathe(engine):
    engine.moge.wobble = 0.05                                               # the measured depth jumps by 5 %
    frames = make_video(engine.dir)
    res, _ = engine(mode="video", frames=frames, grid=H * W // 4, keyframe_interval=6, hidden_step=3)
    assert res["event"] == "result" and res["frames"] == 8
    got, sizes, keys = read_frames(res, 8)
    assert keys == [True] + [False] * 5 + [True, False]
    gh, gw = res["grid"]
    front = gh * gw
    assert res["count"] == front + len(range(1, gh, 3)) * len(range(1, gw, 3))
    # the wall stays where it is although every measurement was different
    corner = np.arange(front).reshape(gh, gw)[10:30, 5:40].ravel()
    z = np.array([f["means"][corner, 2] for f in got])
    assert np.abs(np.diff(z, axis=0)).max() < 0.03 and np.abs(z.mean() - 4 * 1.0) < 0.35
    # each splat stays at its own point of the picture
    u = np.array([f["means"][:front, 0] / f["means"][:front, 2] for f in got])
    assert np.abs(u - u[0]).max() < 1e-3
    # still frames cost far less than a whole one
    assert sizes[2] < 0.45 * sizes[0]
    # the ball moves with the picture, at its own depth
    col = np.arange(front).reshape(gh, gw)[gh // 2]
    near0, near7 = (np.nonzero(f["means"][col, 2] < 3)[0].mean() for f in (got[0], got[7]))
    assert near7 - near0 == pytest.approx(4 * 3.0 / 2, abs=1.0)
    # what is hidden shows up right behind it, and only there
    hid = got[7]["opacity"][front:]
    assert 0.002 < (hid > 0.1).mean() < 0.2
    assert np.abs(got[7]["means"][front:][hid > 0.1][:, 2] - z[7].mean()).max() < 0.4


def test_an_interrupted_video_goes_on_where_it_stopped(engine):
    frames = make_video(engine.dir)
    whole, _ = engine(mode="video", frames=frames, grid=H * W // 16, keyframe_interval=30, output_dir=str(
        engine.dir / "whole"))
    want, _, _ = read_frames(whole, 8)
    part, _ = engine(mode="video", frames=frames, grid=H * W // 16, keyframe_interval=30)
    folder = part["outputs"]["frames_dir"]
    os.remove(f"{folder}/000004.bin.json")                                  # stopped while writing frame 5
    again, events = engine(mode="video", frames=frames, grid=H * W // 16, keyframe_interval=30)
    assert any("continuing from frame 5" in e.get("message", "") for e in events)
    got, _, keys = read_frames(again, 8)
    assert keys == [True, False, False, False, True, False, False, False]
    for a, b in zip(got, want):
        assert np.abs(a["means"] - b["means"]).max() < 0.05


def test_people_get_their_own_shape_and_the_world_their_size(monkeypatch):
    import human_geometry as hg

    truth, pic = world(H, W)
    ball = truth < 3
    monkeypatch.setattr(hg, "load", lambda path, task, device, torch: (task, "sapiens2_1b"))
    monkeypatch.setattr(hg, "people_mask", lambda net, img, torch, device: ball)

    def pointmap(net, img, box, f_px, torch, device):
        y0, y1, x0, x1 = box
        return truth[y0:y1, x0:x1] * 0.8, 300.0                                # its own, smaller world
    monkeypatch.setattr(hg, "pointmap_depth", pointmap)
    flat = np.where(ball, 1.9, 4.0)                                         # the scene's depth: a flat person
    p = fw.People("seg", "pm", torch.device("cpu"), torch)
    depth, info, weight = p.shape(pic, flat, F_PX)
    inside = weight == 1
    relief = depth[inside] / truth[inside]
    assert inside.sum() > 5000 and relief.std() < 1e-3                      # the ball's roundness, not the flat one
    assert info["count"] == 1 and info["scale"] == pytest.approx(0.8 * np.median(truth[ball]) / 1.9, rel=0.02)
    assert np.array_equal(depth[~ball], flat[~ball]) and weight[~ball].max() == 0
    assert fw.world_scale([info["scale"], None]) == pytest.approx(info["scale"]) and fw.world_scale([]) == 1.0
    assert fw.world_scale([9.0]) == 2.0
    # a video keeps its crop while the person stays inside it
    v = fw.People("seg", "pm", torch.device("cpu"), torch, several=False)
    v.shape(pic, flat, F_PX)
    first = v.box
    ball = np.roll(ball, 2, 1)
    monkeypatch.setattr(hg, "people_mask", lambda net, img, torch, device: ball)
    v.shape(pic, flat, F_PX)
    assert v.box == first
    ball = np.roll(ball, 40, 1)
    monkeypatch.setattr(hg, "people_mask", lambda net, img, torch, device: ball)
    v.shape(pic, flat, F_PX)
    assert v.box != first


def test_without_the_people_model_the_scene_is_used(monkeypatch, capsys):
    import human_geometry as hg

    def broken(*a):
        raise RuntimeError("no such file")
    monkeypatch.setattr(hg, "load", broken)
    p = fw.People("seg", "pm", torch.device("cpu"), torch)
    d = np.ones((20, 30))
    out, info, weight = p.shape(np.zeros((20, 30, 3), np.uint8), d, 30.0)
    assert out is d and info["count"] == 0 and weight.sum() == 0
    assert "not available" in capsys.readouterr().out


def test_splat_files(tmp_path):
    n = 10
    s = {"means": torch.rand(n, 3), "scales": torch.rand(n, 3) + 0.1, "quats": torch.rand(n, 4),
         "colors": torch.rand(n, 3), "opacity": torch.rand(n)}
    s["means"][3, 1] = float("nan")
    s["scales"][5, 0] = 0
    assert splat_io.save(tmp_path / "a.npz", s, {"fx": 1.5}, {"note": "ñ"}) == 8
    d = splat_io.load(tmp_path / "a.npz")
    assert d["camera"] == {"fx": 1.5} and d["meta"] == {"note": "ñ"} and len(d["means"]) == 8
    assert (d["provenance"] == splat_io.INFERRED).all() and d["colors"].dtype == np.float32
    with pytest.raises(ValueError):
        splat_io.save(tmp_path / "b.npz", {**s, "opacity": torch.rand(4)})
