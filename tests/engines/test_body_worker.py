"""workers/body_worker.py from the pictures to the stage, with stand-ins for the four big networks (CPU)."""

import json
import math
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("fdanyone")

import body_worker  # noqa: E402
import body_world as bw  # noqa: E402
import human_geometry  # noqa: E402
import matte  # noqa: E402
import metric_depth  # noqa: E402
import people  # noqa: E402
import pictures  # noqa: E402
from _protocol import BadInput  # noqa: E402
from imaginary_card import DEV  # noqa: E402

H, W, FOV = 960, 640, 40.0
F = W / 2 / math.tan(math.radians(FOV) / 2)
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])


class World:
    """The mannequin in a room, filmed from yaw 30, 12 degrees from above. Its picture says who is who by colour."""

    def __init__(self, n=1, walk=0.0, guest=False):
        self.w2c = people.filmed_from(30, 12, 3.6)
        p = people.skeleton()
        v, self.tri = people.skin(p)
        step = np.linspace(0, walk, n)[:, None, None] * np.array([1.0, 0, 0])
        self.points, self.skin = people.move(self.w2c, p + step), people.move(self.w2c, v + step)
        self.frames = []
        for s in self.skin:
            img = np.zeros((H, W, 3), np.uint8)
            img[...] = (40, 90, 160)
            if guest:
                img[300:700, 560:620] = (200, 60, 160)
            img[bw.silhouette(s, self.tri, K, np.eye(4), H, W)] = (210, 130, 60)
            self.frames.append(img)

    def normals(self, h, w):
        up, wall = self.w2c[:3, 1], self.w2c[:3, :3] @ [0.6, 0, 0.8]
        n = np.empty((h, w, 3))
        n[:h // 2], n[h // 2:] = wall, up
        return n


@pytest.fixture
def world(monkeypatch):
    """Sets the stand-ins for a World; returns a function that makes one."""
    state = {}

    def moge_pass(model, img, fov, level, flip, steps, device, torch):
        h, w = img.shape[:2]
        f = w / 2 / math.tan(math.radians(fov or FOV + 2) / 2)
        depth = np.full((h, w), 6.0)
        who = img[..., 0] > 120
        depth[who] = 1.08 * 3.6                      # the scene puts the person 8 % further away
        return depth, state["w"].normals(h, w), np.ones((h, w), bool), np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])

    class Cut:
        def __init__(self, path, device, log=print):
            pass

        def alpha(self, img):
            return (np.asarray(img)[..., 0] > 120).astype(np.uint8) * 255

        def closely(self, rgb, near=None):
            return (rgb[:, :1] > 120 / 255).float()

        def run(self, pictures):
            return ((self.alpha(p), p) for p in pictures)

    class Body:
        def __init__(self, ckpt, rig, device):
            self.faces = state["w"].tri

        def __call__(self, picture, outline, K_used, hands=True):
            assert outline.shape == picture.shape[:2] and outline.dtype == bool
            state.setdefault("lens", []).append(K_used[0, 0])
            i = next(k for k, f in enumerate(state["w"].frames) if np.array_equal(f, picture))
            return {"points": state["w"].points[i], "surface": state["w"].skin[i]}

    monkeypatch.setitem(sys.modules, "human_body", types.SimpleNamespace(Body=Body))
    monkeypatch.setattr(body_worker, "load_moge", lambda path, device: None)
    monkeypatch.setattr(metric_depth, "moge_pass", moge_pass)
    monkeypatch.setattr(human_geometry, "load", lambda *a: ("net", "arch"))
    monkeypatch.setattr(human_geometry, "people_mask", lambda net, img, torch, device: np.asarray(img)[..., 0] > 120)
    monkeypatch.setattr(matte, "Matte", Cut)
    said = []
    monkeypatch.setattr(body_worker, "log", said.append)
    results = []
    monkeypatch.setattr(body_worker, "emit", lambda event, **kw: results.append((event, kw)))

    def start(**kw):
        state.clear()
        state["w"] = World(**kw)
        return state["w"], said, results, state
    return start


def request(tmp_path, w, **kw):
    files = []
    for i, f in enumerate(w.frames):
        files.append(str(tmp_path / f"in{i}.png"))
        Image.fromarray(f).save(files[-1])
    out = tmp_path / "out"
    req = {"output_dir": str(out), "fps": 30, "fov_x": FOV, "moge_path": "", "human_seg": "", "body_ckpt": "",
           "body_rig": "", "birefnet_path": "", "views": {"per_layer": 6, "pitches": [15], "span": 180}, "front_side": 800}
    req.update({"mode": "photo", "image": files[0]} if len(files) == 1 else {"mode": "video", "frames": files}, **kw)
    return req, out


def test_a_photo_becomes_a_stage_with_cameras(tmp_path, world):
    w, said, results, state = world()
    req, out = request(tmp_path, w)
    body_worker.make(req, torch.device(DEV), torch)
    event, res = results[-1]
    assert event == "result" and res["frames"] == 1
    rig = json.loads((out / "rig.json").read_text())
    body = np.load(out / "body.npz")
    # the EXIF lens is used, and the filming camera sees the stage as it was filmed
    assert state["lens"] == [pytest.approx(F)] and rig["filmed"]["fov_x"] == FOV
    assert np.allclose(people.move(np.array(rig["filmed"]["w2c"][0]), body["points"][0]), w.points[0], atol=1e-5)
    assert rig["report"]["up_from"] == "floors and walls" and rig["source_yaw"] == pytest.approx(30, abs=1.5)
    assert body["surface"][..., 1].min() == pytest.approx(0, abs=1e-5)
    R, at = np.array(rig["filmed"]["w2c"][0])[:3, :3], w.points[0].mean(0)              # what is level, and where they are, for the viewers
    assert np.allclose(rig["report"]["up"], R @ [0, 1, 0], atol=1e-4) and np.linalg.norm(np.array(rig["report"]["centre"]) - at) < 0.35
    assert rig["scene_scale"] == pytest.approx(1.08, abs=0.05) and rig["report"]["overlap"] > 0.9
    assert len(rig["targets"]) == 6 and rig["proposals"] == [] and rig["report"]["people"] == 1
    # the high-resolution cut-out and its lens: the head is where the body says
    rgb, alpha = pictures.load_cutout(str(out / "front" / "0000"))
    front = rig["front"][0]
    assert rgb.shape == (front["height"], front["width"], 3) and alpha.shape == rgb.shape[:2] and front["height"] <= 800
    seen = bw.silhouette(body["surface"][0], body["faces"], front["K"], np.array(rig["filmed"]["w2c"][0]), *alpha.shape)
    assert matte.overlap(seen, alpha > 127) > 0.95
    source = np.load(out / "source.npy")
    assert source.shape == (1, 1280, 704, 3) and (out / "body.jpg").exists()
    lens = np.diag([704 / front["width"], 1280 / front["height"], 1]) @ front["K"]
    seen = bw.silhouette(body["surface"][0], body["faces"], lens, np.array(rig["filmed"]["w2c"][0]), 1280, 704)
    assert matte.overlap(seen, np.abs(source[0].astype(int) - [210, 130, 60]).max(2) < 30) > 0.9


def test_a_clip_has_one_camera_per_frame_and_says_how_many_people(tmp_path, world):
    w, said, results, _ = world(n=12, walk=0.2, guest=True)
    req, out = request(tmp_path, w, views={"per_layer": 12, "pitches": [15], "span": 360})
    body_worker.make(req, torch.device(DEV), torch)
    rig = json.loads((out / "rig.json").read_text())
    body = np.load(out / "body.npz")
    assert rig["frames"] == 12 and len(rig["filmed"]["w2c"]) == 12 and len(rig["front"]) == 12
    assert len(rig["targets"]) == 12 and [round(c["yaw"]) for c in rig["proposals"]] == [60, 135, 210, 285, 0, 180]
    for k in (0, 6, 11):
        assert np.allclose(people.move(np.array(rig["filmed"]["w2c"][k]), body["points"][k]), w.points[k], atol=0.01)
    assert rig["report"]["people"] == 2 and any("2 people" in s for s in said)
    alpha = pictures.load_cutout(str(out / "front" / "0005"))[1]
    whole = np.asarray(Image.open(req["frames"][5]))
    assert (alpha > 127).mean() > 0.05 and np.load(out / "source.npy").shape == (12, 1280, 704, 3)
    assert (whole[..., 2] == 160).any()


def test_pictures_without_a_person_are_refused(tmp_path, world):
    w, *_ = world()
    w.frames[0][...] = 0
    req, _ = request(tmp_path, w)
    with pytest.raises(BadInput, match="No person") as e:
        body_worker.make(req, torch.device(DEV), torch)
    assert e.value.code == "no_person"                              # the app may go on with the engine for objects


def test_something_without_the_shape_of_a_person_is_refused(tmp_path, world, monkeypatch):
    w, *_ = world()
    req, _ = request(tmp_path, w)
    monkeypatch.setattr(body_worker, "_overlap", lambda *a: 0.2)
    with pytest.raises(BadInput, match="shape of a person") as e:
        body_worker.make(req, torch.device(DEV), torch)
    assert e.value.code == "no_person"


def test_gaps_in_a_clip_are_filled():
    a, b = {"points": np.zeros((2, 3)), "surface": np.zeros((4, 3))}, {"points": np.ones((2, 3)), "surface": np.ones((4, 3))}
    p, s = body_worker.fill_gaps([None, a, None, None, None, b, None])
    assert np.allclose(p[:, 0, 0], [0, 0, 0.25, 0.5, 0.75, 1, 1]) and s.shape == (7, 4, 3)


def test_a_bad_input_is_told_as_it_is(tmp_path, monkeypatch, capsys):
    import _protocol

    req = tmp_path / "r.json"
    req.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["w", str(req)])

    for more in ((), ("no_person",)):
        def main(r):
            raise BadInput("Choose another photo.", *more)
        with pytest.raises(SystemExit):
            _protocol.run(main)
        line = capsys.readouterr().out.strip()
        assert json.loads(line[len(_protocol.PREFIX):]) == {"code": more[0] if more else "bad_input", "message": "Choose another photo.", "event": "error"}
