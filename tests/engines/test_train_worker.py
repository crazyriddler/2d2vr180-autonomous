"""workers/train_worker.py from the files of the first two steps to splats, on small pictures of the mannequin (CPU)."""

import json
import math

import body_motion as bm
import gs_render
from imaginary_card import DEV
import numpy as np
import people
import pictures
import pytest
import splat_io
import splv_codec
import torch
import train_worker as W
import tensor_file

CROP = (30, 40)                                     # the person's crop in the filmed picture: top, left
FILMED = np.array([[200.0, 0, 90], [0, 200, 110], [0, 0, 1]])


def T(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=DEV)


def prepare(folder, frames, yaws, spoilt=()):
    bodies = [people.skin(people.skeleton(arm=0.3 + 0.2 * i), rings=14, sides=14) for i in range(frames)]
    surface, faces = np.array([b[0] for b in bodies]), bodies[0][1]
    paint = people.painted(surface[0], faces, 12000)
    film = people.filmed_from(8, 5, distance=2.7, height=0.85)
    lens = FILMED - np.array([[0, 0, CROP[1]], [0, 0, CROP[0]], [0, 0, 0]])
    view = np.array([[185.0, 0, 40], [0, 185, 72], [0, 0, 1]])
    shoot = [("front", lens, film, 160, 100)] + [(f"{i:02d}", view, people.filmed_from(y, 10, 2.4, 0.9), 144, 80) for i, y in enumerate(yaws)]
    truth = {}
    for name, K, w2c, h, w in shoot:
        where = folder / name if name == "front" else folder / "views" / name
        where.mkdir(parents=True)
        (folder / "relief" / name).mkdir(parents=True)
        for f in range(frames):
            rgb, a, d = people.picture(paint, surface[f], faces, K, w2c, h, w)
            if name in spoilt:
                rgb = np.zeros_like(rgb) + np.array([0, 255, 0], np.uint8)
            pictures.save_jpg(str(where / f"{f:04d}.jpg"), rgb)
            pictures.save_png(str(where / f"{f:04d}.png"), a)
            if f % 2 == 0:
                np.save(folder / "relief" / name / f"{f:04d}.npy", (d * 1.02).astype(np.float32))
            truth[name, f] = rgb, a
    record = lambda i, s: {"id": i, "yaw": yaws[i], "pitch": 10, "K": s[1].tolist(), "w2c": s[2].tolist(), "height": s[3], "width": s[4]}   # noqa: E731
    rig = {"mode": "photo" if frames == 1 else "video", "frames": frames, "fps": 30, "scene_scale": 1.1,
           "filmed": {"width": 180, "height": 220, "fov_x": math.degrees(2 * math.atan(90 / 200)), "K": FILMED.tolist(), "w2c": [film.tolist()] * frames},
           "front": [{"height": 160, "width": 100, "K": lens.tolist()}] * frames, "targets": [record(i, s) for i, s in enumerate(shoot[1:])]}
    (folder / "rig.json").write_text(json.dumps(rig))
    np.savez(folder / "body.npz", surface=surface.astype(np.float32), points=np.zeros((frames, 70, 3)), faces=faces, **bm.handles(surface, faces, count=150))
    views = [{"good": f"{i:02d}" not in spoilt, "bad_frames": [1] if frames > 1 and i == 2 else []} for i in range(len(yaws))]
    (folder / "views.json").write_text(json.dumps({"views": views}))
    return truth


@pytest.fixture
def results(monkeypatch):
    out = {"result": [], "progress": []}
    monkeypatch.setattr(W, "emit", lambda event, **kw: out["result"].append(kw))
    monkeypatch.setattr(W, "progress", lambda value, message="": out["progress"].append((value, message)))
    return out


def request(folder, **more):
    return {"output_dir": str(folder / "out"), "rig": str(folder / "rig.json"), "body": str(folder / "body.npz"), "front_dir": str(folder / "front"),
            "views_dir": str(folder / "views"), "views": str(folder / "views.json"), "relief_dir": str(folder / "relief"),
            "splats": 2500, "voxel": 0.02, "pixels": 20_000, **more}


def against_the_film(s, rgb, a):
    """The splats drawn by the filming camera (whole picture), cut where the crop is, against the picture: dB."""
    with torch.no_grad():
        out, cover, _ = gs_render.render(T(s["means"]), T(s["quats"]), T(s["scales"]), T(s["opacity"]), T(s["colors"]), T(FILMED), torch.eye(4, device=DEV), 220, 180)
    out, cover = (x[CROP[0]:CROP[0] + 160, CROP[1]:CROP[1] + 100] for x in (out, cover))
    there = (T(a) > 5) | (cover > 0.02)
    return float(-10 * torch.log10(((out - T(rgb) / 255 * (T(a) / 255)[..., None])[there] ** 2).mean()))


def test_a_photo(tmp_path, results):
    truth = prepare(tmp_path, 1, list(range(0, 360, 45)), spoilt=("05",))
    W.make(request(tmp_path, steps=110), torch.device(DEV), torch)
    r = results["result"][-1]
    assert r["camera"] == {"width": 180, "height": 220, "fx": 200.0, "fy": 200.0, "cx": 90.0, "cy": 110.0}
    s = splat_io.load(r["outputs"]["splats"])
    assert len(s["means"]) == r["count"] and 1800 < r["count"] < 4000 and s["means"][:, 2].min() > 1.5
    assert against_the_film(s, *truth["front", 0]) > 21
    report = r["report"]
    assert report["views_used"] == 7 and report["relief"] == 8 and report["front_db"] > 21 and report["views_db"] > 18
    assert report["unconfirmed"] < 0.05 and report["engine"] == "torch"
    assert len(report["views_off_px"]) == 7 and 0 <= max(report["views_off_px"]) < 3                       # these views do agree
    # what the photo shows is told from what was drawn by the network; the green view was not used
    kinds = np.bincount(s["provenance"], minlength=4)
    assert kinds[splat_io.INFERRED] > 600 and kinds[splat_io.GENERATIVE] > 400 and kinds[splat_io.OBSERVED] == 0
    green = (s["colors"][:, 1] > 0.6) & (s["colors"][:, 0] < 0.3)
    assert green.mean() < 0.01
    assert pictures.read_picture(r["outputs"]["around"]).shape[0] == 2 * 144
    values = [p for p, _ in results["progress"]]
    assert values == sorted(values) and values[-1] == 1


def test_a_clip(tmp_path, results):
    truth = prepare(tmp_path, 4, list(range(0, 360, 60)))
    W.make(request(tmp_path, steps=110, keyframe_interval=3, relief_dir=None), torch.device(DEV), torch)
    r = results["result"][-1]
    assert r["frames"] == 4 and r["report"]["relief"] == 0
    prev, moved = None, []
    for i in range(4):
        data = (tmp_path / "out" / "frames" / f"{i:06d}.bin").read_bytes()
        note = json.loads((tmp_path / "out" / "frames" / f"{i:06d}.bin.json").read_text())
        assert note["key"] == (i % 3 == 0) and note["bytes"] == len(data)
        prev = splv_codec.decode_frame(data, r["count"], None if note["key"] else prev)
        s = splv_codec.dequantize(prev, r["quant"])
        s["opacity"] = np.asarray(s["opacity"]).reshape(-1)
        assert against_the_film(s, *truth["front", i]) > 18.5, i
        moved.append(s["means"])
    # the same splats in every frame: those of the arms travel, those of the legs stay
    way = np.linalg.norm(moved[3] - moved[0], axis=1)
    assert np.quantile(way, 0.99) > 0.15 and np.median(way) < 0.03
    kinds = np.load(r["outputs"]["provenance"])
    assert len(kinds) == r["count"] and (kinds == splat_io.INFERRED).mean() > 0.2 and (kinds == splat_io.GENERATIVE).mean() > 0.2


def test_pictures_are_read_ahead_in_order(tmp_path):
    for i in range(6):
        pictures.save_jpg(str(tmp_path / f"0_{i}.jpg"), np.full((40, 30, 3), 40 * i, np.uint8))
        a = np.zeros((40, 30), np.uint8)
        a[5 + i:20, 3:9] = 255
        pictures.save_png(str(tmp_path / f"0_{i}.png"), a)
    album = W.Album(lambda c, f: str(tmp_path / f"{c}_{f}"), torch.device(DEV), False, torch, threads=2, ahead=3)
    album.follow([(0, i) for i in (4, 1, 5, 0)])
    for i in (4, 1, 3, 5, 0):                               # 3 was not announced
        rgb, a, box = album(0, i)
        assert abs(int(rgb[0, 0, 0]) - 40 * i) < 3 and box == (5 + i, 3, 20, 9)
    kept = W.Album(lambda c, f: str(tmp_path / f"{c}_{f}"), torch.device(DEV), True, torch)
    assert kept(0, 2)[0] is kept(0, 2)[0]


def filters(checkpoints):
    """The released VGG-19 file's tensors, with random numbers."""
    torch.manual_seed(0)
    return {k: 0.05 * torch.randn(v[1]) for k, v in checkpoints["vgg19"]["tensors"].items() if k.startswith("conv")}


def test_the_perceptual_distance(tmp_path, checkpoints):
    """The released file's layers, with random weights; none for the same picture, more for a different one."""
    from safetensors.torch import save_file

    save_file(filters(checkpoints), tmp_path / "vgg.safetensors")
    look = W.Perceptual(str(tmp_path / "vgg.safetensors"), torch.device(DEV), torch)
    a = torch.rand(64, 48, 3, device=DEV, requires_grad=True)
    b = (a.detach() + 0.1 * torch.randn(64, 48, 3, device=DEV)).clamp(0, 1)
    d = look(a, b)
    assert look(a, a.detach()) == 0 and 0 < look(a, b) < look(a, torch.rand(64, 48, 3, device=DEV))
    d.backward()
    assert a.grad.abs().sum() > 0


def test_the_perceptual_distance_teaches_with_large_pictures(tmp_path, checkpoints):
    """What a pixel adds to the mean over a picture is tiny: in float16 the whole gradient was zero, without any error."""
    from safetensors.torch import save_file

    save_file(filters(checkpoints), tmp_path / "vgg.safetensors")
    look = W.Perceptual(str(tmp_path / "vgg.safetensors"), torch.device(DEV), torch)
    y, x = torch.meshgrid(torch.linspace(0, 1, 256, device=DEV), torch.linspace(0, 1, 256, device=DEV), indexing="ij")
    b = torch.stack([0.5 + 0.4 * torch.sin(30 * x), 0.5 + 0.4 * torch.sin(24 * y), x * y], 2)
    first = (b + 0.1 * torch.randn_like(b)).clamp(0, 1)

    def lesson():
        a = first.clone().requires_grad_()
        (0.05 * look(a, b)).backward()
        return a.grad.flatten()

    here = lesson()                                         # in the precision of this machine
    look.dtype, look.weights = torch.float32, [tuple(v.float() for v in w) for w in look.weights]
    whole = lesson()
    assert float(torch.nn.functional.cosine_similarity(here, whole, 0)) > 0.95 and 0.9 < float(here.norm() / whole.norm()) < 1.1


def test_how_many_outlines_must_agree():
    for n, wrong in ((4, 0), (6, 1), (7, 1), (13, 1), (25, 3)):
        assert (n - wrong) / n >= W.share_that_agrees(n) > (n - wrong - 1) / n
    assert tensor_file.TensorFile
