"""workers/views_worker.py from the prepared person to the cut-out views, with stand-ins for the networks (CPU).

The stand-ins hand on what they are given: the drawings travel as features and latents and come out as the picture of
someone where the drawing has something. So each saved view shows the body that its own camera and frame should show."""

import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
import torch

pytest.importorskip("fdanyone")

import body_world as bw  # noqa: E402
import matte  # noqa: E402
import people  # noqa: E402
import pictures  # noqa: E402
import views_net  # noqa: E402
import views_worker as W  # noqa: E402
from _protocol import BadInput  # noqa: E402
from imaginary_card import DEV  # noqa: E402


def prepare(folder, n, coverage):
    """What body_worker.py leaves for n frames of the mannequin, who walks and moves the arms."""
    walk = np.linspace(0, 0.3, n)[:, None, None] * np.array([1.0, 0, 0])
    points = np.stack([people.skeleton(arm=0.3 + 0.5 * k / max(1, n - 1)) for k in range(n)]) + walk
    skin = [people.skin(p, rings=40, sides=24) for p in points]
    surface = np.stack([v for v, _ in skin])
    plan = bw.plan(*coverage, 0.0)
    w2c = people.filmed_from(0)
    K = np.array([[1500.0, 0, 540], [0, 1500.0, 960], [0, 0, 1]])
    masks = np.stack([bw.silhouette(people.move(w2c, s), skin[0][1], K, np.eye(4), 1920, 1080) for s in surface]).astype(np.uint8)
    seen = people.move(w2c, points)
    targets, first, _ = bw.cameras(points, surface, seen, seen, K, masks * 255, plan)
    rig = {"mode": "photo" if n == 1 else "video", "frames": n, "fps": 30, "body_height": 1.8, "plan": plan.to_dict(),
           "front": [{"height": 900, "width": 500, "K": [[1000, 0, 250], [0, 1000, 450], [0, 0, 1]]}] * n,
           "targets": [bw.as_record(c) for c in targets], "proposals": [bw.as_record(c) for c in first]}
    (folder / "rig.json").write_text(json.dumps(rig))
    np.savez(folder / "body.npz", points=points.astype(np.float32), surface=surface.astype(np.float32), faces=skin[0][1], rest=n - 1)
    np.save(folder / "source.npy", np.full((n, 1280, 704, 3), 90, np.uint8))
    return rig


@pytest.fixture
def networks(monkeypatch):
    """Stand-ins; returns what they were asked."""
    asked = {"denoise": [], "decode": [], "spoil": set(), "fail": False}

    class Encoder:
        def __init__(self, path, device):
            pass

        def __call__(self, frames):
            last = frames[torch.tensor([0] + list(range(4, len(frames), 4)))]          # the last picture of each instant
            ink = torch.nn.functional.max_pool2d((last.amax(-1) > 60).float()[None], 8)  # (1,f,160,88)
            return torch.nn.functional.max_pool2d(ink, 9, 1, 4).cpu()                         # someone around those lines

        def empty(self, frames):
            return torch.zeros(1, (frames - 1) // 4 + 1, 160, 88)

    class Auto:
        def __init__(self, path, device, log=print):
            pass

        def encode(self, frames):
            assert frames.shape[1:] == (1280, 704, 3)
            return torch.zeros(1, (frames.shape[0] - 1) // 4 + 1, 160, 88)

        def decode(self, latent, until=None):
            if asked["fail"]:
                raise RuntimeError("the lights went out")
            v = len(asked["decode"])
            asked["decode"].append(until)
            of = torch.tensor([0] + [i for i in range(1, latent.shape[1]) for _ in range(4)])[:until]
            on = (latent[0] > 0.5).repeat_interleave(8, 1).repeat_interleave(8, 2) & (v not in asked["spoil"])
            two = torch.tensor([[40, 40, 40], [200, 120, 80]], dtype=torch.uint8)
            return two[on.long()][of]

    class Views:
        blocks = [0, 1]

        def __init__(self, checkpoint, adapter, device, budget=None, log=print):
            pass

        def noise(self, count, seed, frames, height, width):
            asked["noise"] = (seed, frames, height, width)
            return torch.zeros(count, 1, (frames - 1) // 4 + 1, 160, 88)

        def denoise(self, latents, sources, context, features, nothing, routes, tick):
            asked["denoise"].append((len(latents), len(sources), routes))
            for groups in routes:
                for _ in groups:
                    for _ in self.blocks:
                        tick()
            return torch.stack(features)

    class Cut:
        def __init__(self, path, device, log=print):
            pass

        def closely(self, rgb, near=None):
            assert near.shape == rgb.shape[-2:] and near.any()
            return (rgb[:, :1] > 0.5).float()

        def run(self, frames):
            return (((f[..., 0] > 120).astype(np.uint8) * 255, f) for f in frames)

    monkeypatch.setattr(views_net, "SkeletonEncoder", Encoder)
    monkeypatch.setattr(views_net, "Autoencoder", Auto)
    monkeypatch.setattr(views_net, "Views", Views)
    monkeypatch.setattr(views_net, "load_context", lambda path: torch.zeros(1, 2, 4))
    monkeypatch.setattr(matte, "Matte", Cut)
    asked["results"], asked["progress"] = [], []
    monkeypatch.setattr(W, "emit", lambda event, **kw: asked["results"].append(kw))
    monkeypatch.setattr(W, "progress", lambda value, message="": asked["progress"].append((value, message)))
    return asked


def request(folder, clip):
    names = {k: str(folder / v) for k, v in (("rig", "rig.json"), ("body", "body.npz"), ("source", "source.npy"))}
    return {"output_dir": str(folder), "checkpoint": "", "adapter": "", "prompt": "", "vae_path": "", "birefnet_path": "",
            "clip": clip, "seed": 7, **names}


def test_a_clip_seen_from_everywhere(tmp_path, networks):
    rig = prepare(tmp_path, 6, (12, [15], 360))
    W.make(request(tmp_path, 9), torch.device(DEV), None, torch)
    # six proposals from the film alone; then the plan, with four of them as references and groups that change
    (count, given, routes), (count2, given2, routes2) = networks["denoise"]
    assert (count, given, routes) == (6, 1, [((0, 1, 2, 3, 4, 5),)] * 4)
    assert (count2, given2) == (12, 5) and len(routes2) == 4 and routes2[0] != routes2[1] and len(routes2[0]) == 2
    assert networks["noise"] == (7, 9, 1280, 704) and networks["decode"] == [6] * 12
    res = networks["results"][-1]
    assert res["usable"] and res["views"] == 12 and res["frames"] == 6 and not (tmp_path / "latents.pt").exists()
    assert res["report"]["covered"] > 0.8
    views = json.loads((tmp_path / "views.json").read_text())["views"]
    assert [v["id"] for v in views] == [c["id"] for c in rig["targets"]] and all(v["good"] for v in views)
    # each file shows its own camera and frame: what that camera drew of that frame, and no other camera did
    points = np.load(tmp_path / "body.npz")["points"]
    encoder = views_net.SkeletonEncoder("", DEV)
    for v, frame in ((0, 0), (3, 4), (7, 4), (11, 0)):
        rgb, alpha = pictures.load_cutout(str(tmp_path / "views" / f"{v:02d}" / f"{frame:04d}"))
        assert rgb.shape == (1280, 704, 3) and np.abs(rgb[alpha == 255].mean(0) - [200, 120, 80]).max() < 6
        far = cv2.dilate((alpha > 0).astype(np.uint8), np.ones((41, 41), np.uint8)) == 0
        assert far.mean() > 0.3 and rgb[far].max() < 4                       # nothing is kept far from the person
        with ThreadPoolExecutor(2) as pool:
            drawn = [encoder(W.drawings(points, c, 1.8, [frame], DEV, torch, pool))[0, 0].numpy() > 0.5 for c in rig["targets"]]
        fit = [matte.overlap(alpha[4::8, 4::8] > 127, d) for d in drawn]
        assert fit[v] > 0.98 and sorted(fit)[-2] < 0.9, (v, frame, np.round(fit, 2))
    values = [p for p, _ in networks["progress"]]
    assert values == sorted(values) and values[-1] <= 1


def test_a_photo_is_taken_at_one_instant(tmp_path, networks, monkeypatch):
    prepare(tmp_path, 1, (6, [15], 180))
    monkeypatch.setattr(W, "stillest", lambda latents, torch: 5)
    W.make(request(tmp_path, 33), torch.device(DEV), None, torch)
    assert [d[:2] for d in networks["denoise"]] == [(6, 1)] and networks["decode"] == [21] * 6
    res = networks["results"][-1]
    assert res["usable"] and res["frames"] == 1 and res["report"]["still_photo_moved"] == 0
    assert sorted(p.name for p in (tmp_path / "views" / "05").iterdir()) == ["0000.jpg", "0000.png"]


def test_an_interrupted_run_keeps_the_views_it_drew(tmp_path, networks):
    prepare(tmp_path, 1, (6, [15], 180))
    networks["fail"] = True
    with pytest.raises(RuntimeError, match="lights"):
        W.make(request(tmp_path, 33), torch.device(DEV), None, torch)
    assert (tmp_path / "latents.pt").exists() and len(networks["denoise"]) == 1
    networks["fail"] = False
    W.make(request(tmp_path, 33), torch.device(DEV), None, torch)
    assert len(networks["denoise"]) == 1 and networks["results"][-1]["usable"]
    # another seed is another result
    networks["fail"] = True
    with pytest.raises(RuntimeError):
        W.make({**request(tmp_path, 33), "seed": 8}, torch.device(DEV), None, torch)
    networks["fail"] = False
    W.make(request(tmp_path, 33), torch.device(DEV), None, torch)
    assert len(networks["denoise"]) == 3


def test_views_without_the_person_are_told(tmp_path, networks):
    prepare(tmp_path, 1, (6, [15], 180))
    networks["spoil"] = {1, 2, 4}
    W.make(request(tmp_path, 33), torch.device(DEV), None, torch)
    res = networks["results"][-1]
    assert not res["usable"] and res["report"]["good_views"] == 3
    picture = pictures.read_picture(res["outputs"]["sheet"]).astype(int)            # those that cannot be trusted have a red frame
    red = (picture[..., 0] > 180) & (picture[..., 1] < 90) & (picture[..., 2] < 90)
    assert picture.shape[0] == 360 and picture.shape[1] == 6 * 198 and red[:3].mean() == pytest.approx(3 / 6, abs=0.02)
    assert [v["good"] for v in json.loads((tmp_path / "views.json").read_text())["views"]] == [True, False, False, True, False, True]


def round_things(monkeypatch):
    """A stand-in for Sapiens2: whoever is in the crop is a half cylinder, 2 m away; returns what it was given."""
    import human_geometry as hg

    given = []

    def depth(net, img, box, lens, torch, device):
        y0, y1, x0, x1 = box
        given.append((img.shape[:2], lens, img[0, 0].tolist()))
        x = np.linspace(-1, 1, x1 - x0)[None]
        return np.repeat(2 - 0.15 * np.sqrt(1 - 0.99 * x ** 2), y1 - y0, 0), lens

    monkeypatch.setattr(hg, "load", lambda path, task, device, torch: (task, {}))
    monkeypatch.setattr(hg, "pointmap_depth", depth)
    return given


def test_the_relief_of_the_pictures_is_measured(tmp_path, networks, monkeypatch):
    prepare(tmp_path, 11, (6, [15], 180))
    networks["spoil"] = {3}
    front = tmp_path / "front"
    front.mkdir()
    for f in range(11):
        a = np.zeros((900, 500), np.uint8)
        a[100:800, 150:350] = 255
        pictures.save_jpg(str(front / f"{f:04d}.jpg"), np.full((900, 500, 3), 90, np.uint8))
        pictures.save_png(str(front / f"{f:04d}.png"), a)
    given = round_things(monkeypatch)
    W.make({**request(tmp_path, 13), "human_pointmap": "x", "front_dir": str(front)}, torch.device(DEV), None, torch)
    res = networks["results"][-1]
    # the film more often than the views; the frame at rest (the last one) always; nothing of the view that failed
    made = {p.name: sorted(int(q.stem) for q in p.iterdir()) for p in (tmp_path / "relief").iterdir()}
    assert made == {"front": [0, 4, 8, 10], **{f"{v:02d}": [0, 8, 10] for v in (0, 1, 2, 4, 5)}}
    assert res["outputs"]["relief_dir"] == str(tmp_path / "relief") and res["report"]["reliefs"] == 19
    # pictures at most 768 high, over grey, with the lens to scale; distances inside the person only
    assert given[0] == ((768, 427), pytest.approx(1000 * 427 / 500), [128, 128, 128]) and all(max(g[0]) <= 768 for g in given)
    d = np.load(tmp_path / "relief" / "front" / "0004.npy")
    assert d.shape == (768, 427) and d.dtype == np.float32 and d[:80].max() == 0 and d[400, 213] == pytest.approx(1.85, abs=0.01)
    assert d[400, 128:299].astype(bool).mean() > 0.9 and d[400, 129] == 0 and d[400, 100] == 0


def test_without_the_relief_there_are_still_views(tmp_path, networks, monkeypatch):
    prepare(tmp_path, 1, (6, [15], 180))
    import human_geometry as hg

    monkeypatch.setattr(hg, "load", lambda *a: (_ for _ in ()).throw(FileNotFoundError("no such model")))
    W.make({**request(tmp_path, 33), "human_pointmap": "x", "front_dir": str(tmp_path)}, torch.device(DEV), None, torch)
    res = networks["results"][-1]
    assert res["usable"] and res["outputs"]["relief_dir"] is None and res["report"]["reliefs"] == 0


def test_short_clips_go_there_and_back():
    assert W.there_and_back(4, 12) == [0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1]
    assert W.there_and_back(1, 5) == [0] * 5 and W.there_and_back(5, 5) == [0, 1, 2, 3, 4] and W.there_and_back(2, 4) == [0, 1, 0, 1]
    with pytest.raises(BadInput, match="at most 5"):
        W.there_and_back(6, 5)


def test_the_stillest_instant():
    z = torch.randn(2, 4, 1, 6, 5).repeat(1, 1, 31, 1, 1) + 0.5 * torch.randn(2, 4, 31, 6, 5)
    z[:, :, 7] = z[:, :, 6] = z[:, :, 8]
    assert W.stillest(z, torch) == 7
    assert W.stillest(z[:, :, :3], torch) == 1


def test_the_quick_outline_of_the_body():
    p = people.skeleton()
    v, tri = people.skin(p, rings=60, sides=40)
    record = {"height": 1280, "width": 704, "K": [[1664, 0, 352], [0, 1664, 640], [0, 0, 1]], "w2c": people.filmed_from(30, 10, 3).tolist()}
    quick = bw.rough_outline(v, record)
    exact = bw.silhouette(v, tri, record["K"], np.array(record["w2c"]), 1280, 704)[2::4, 2::4]
    assert quick.shape == (320, 176) and matte.overlap(quick, exact) > 0.85
