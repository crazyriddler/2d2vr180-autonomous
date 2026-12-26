"""workers/join_worker.py: a subject and its scene, each with its own idea of sizes, end up in one place (NumPy only)."""

import json

import join_worker as J
import numpy as np
import pytest
import splat_io
import splv_codec as codec

W, H, F = 320, 240, 260.0
CAMERA = {"width": W, "height": H, "fx": F, "fy": F, "cx": W / 2, "cy": H / 2}
SIZE = 1.25                                          # the scene is measured this much larger than the subject


def patch(z, box, colour, step=2):
    """Splats on a flat piece of the picture (left, top, right, bottom) at distance z."""
    v, u = np.mgrid[box[1]:box[3]:step, box[0]:box[2]:step].reshape(2, -1) + 0.5
    n = len(u)
    return {"means": np.stack([(u - W / 2) / F * z, (v - H / 2) / F * z, np.full(n, z)], 1).astype(np.float32),
            "scales": np.full((n, 3), step * z / F, np.float32), "quats": np.tile(np.float32([1, 0, 0, 0]), (n, 1)),
            "colors": np.tile(np.float32(colour), (n, 1)), "opacity": np.full(n, 0.95, np.float32)}


def parts(shift=0):
    """A person 2 m away (their back at 2.3 m) before a wall at 4 m, which the scene puts at 4 m times SIZE."""
    box = (120 + shift, 40, 200 + shift, 230)
    person = splat_io.join(patch(2.0, box, [1, 0, 0]), patch(2.3, box, [0.5, 0, 0]))
    depth = np.full((H // 2, W // 2), 4 * SIZE, np.float32)
    depth[box[1] // 2:box[3] // 2, box[0] // 2:box[2] // 2] = 2 * SIZE
    depth[:3] = np.nan
    return person, patch(4 * SIZE, (0, 0, W, H), [0, 0, 1], 4), depth


@pytest.fixture
def results(monkeypatch):
    out = []
    monkeypatch.setattr(J, "emit", lambda event, **kw: out.append(kw))
    monkeypatch.setattr(J, "progress", lambda *a: None)
    monkeypatch.setattr(J, "log", lambda *a: None)
    return out


def test_a_photo(tmp_path, results):
    person, wall, depth = parts()
    splat_io.save(tmp_path / "person.npz", dict(person, provenance=np.full(len(person["means"]), 2)), CAMERA, {"who": "a person"})
    splat_io.save(tmp_path / "scene.npz", wall, CAMERA, {"what": "a wall"})
    np.savez(tmp_path / "original.npz", frames=[0], depth=depth[None])
    J.main({"mode": "photo", "output_dir": str(tmp_path / "out"), "original": str(tmp_path / "original.npz"),
            "subject": str(tmp_path / "person.npz"), "scene": str(tmp_path / "scene.npz")})
    r = results[-1]
    s, n = splat_io.load(r["outputs"]["splats"]), len(person["means"])
    assert r["scene_scale"] == pytest.approx(1 / SIZE, rel=1e-3) and r["count"] == n + len(wall["means"]) == len(s["means"])
    assert (s["means"][:n] == person["means"]).all() and (s["provenance"][:n] == 2).all() and (s["provenance"][n:] == 1).all()
    assert s["means"][n:, 2] == pytest.approx(4.0, rel=1e-3) and s["scales"][n:] == pytest.approx(wall["scales"] / SIZE, rel=1e-3)
    # from the camera the wall is where it was
    a, b = s["means"][n:], wall["means"]
    assert a[:, :2] / a[:, 2:] == pytest.approx(b[:, :2] / b[:, 2:], abs=1e-5)
    assert s["camera"] == CAMERA and s["meta"]["subject"] == {"who": "a person"} and s["meta"]["scene"] == {"what": "a wall"}


def write(folder, clip, quant, every):
    folder.mkdir()
    prev = None
    for i, s in enumerate(clip):
        arr = codec.quantize(*(s[k] for k in ("means", "scales", "quats", "colors", "opacity")), quant)
        key = i % every == 0
        (folder / f"{i:06d}.bin").write_bytes(codec.encode_frame(arr, None if key else prev))
        (folder / f"{i:06d}.bin.json").write_text(json.dumps({"key": key}))
        prev = arr
    return {"frames_dir": str(folder), "count": len(clip[0]["means"]), "quant": quant}


@pytest.mark.parametrize("other_ranges", [False, True])
def test_a_clip(tmp_path, results, other_ranges):
    n = 7
    clip = [parts(3 * i) for i in range(n)]
    quant = codec.default_quant(63, 50)
    subject = write(tmp_path / "subject", [c[0] for c in clip], quant, 5)
    scene = write(tmp_path / "scene", [c[1] for c in clip], codec.default_quant(80, 60) if other_ranges else quant, 3)
    np.savez(tmp_path / "original.npz", frames=[0, 3, 6], depth=np.stack([clip[i][2] for i in (0, 3, 6)]))
    J.main({"mode": "video", "output_dir": str(tmp_path / "out"), "original": str(tmp_path / "original.npz"), "camera": CAMERA,
            "subject": subject, "scene": scene, "frames": n, "keyframe_interval": 4})
    r = results[-1]
    assert r["scene_scale"] == pytest.approx(1 / SIZE, rel=5e-3) and r["count"] == subject["count"] + scene["count"] and r["quant"] == quant
    prev, k = None, subject["count"]
    for i in range(n):
        name = tmp_path / "out" / "frames" / f"{i:06d}.bin"
        key = json.loads((name.parent / (name.name + ".json")).read_text())["key"]
        assert key == (i % 4 == 0)
        prev = codec.decode_frame(name.read_bytes(), r["count"], None if key else prev)
        s = codec.dequantize(prev, r["quant"])
        assert np.abs(s["means"][:k] - clip[i][0]["means"]).max() < 2e-3
        wall = clip[i][1]
        assert np.abs(s["means"][k:, 2] - 4).max() < 0.03 and np.abs(s["means"][k:] - wall["means"] / SIZE).max() < 0.03
        assert s["scales"][k:] == pytest.approx(wall["scales"] / SIZE, rel=0.06) and s["colors"][k:, 2].min() > 0.99


def test_a_subject_that_is_hardly_seen_changes_nothing(results):
    person, _, depth = parts()
    assert J.scene_scale(person, np.full_like(depth, np.nan), CAMERA) is None
    assert J.settle([None]) == 1.0 and J.settle([0.8, None, 0.9, 5.0]) == 0.9
