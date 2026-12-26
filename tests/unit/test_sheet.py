"""backends/sheet.py: the picture with the result from several places."""

import numpy as np

from helpers import FakeRuntimes
from twod2vr.backends.base import BackendContext
from twod2vr.backends.sheet import cameras, views_sheet
from twod2vr.scene import Camera, GaussianScene, load_scene


def test_the_cameras_are_where_their_names_say():
    places = dict(cameras(Camera(1600, 1200, 1500, 1500, 800, 600), 2.0))
    eye = {name: np.array(c["c2w"])[:3, 3] for name, c in places.items()}
    assert np.allclose(eye["the photo"], 0) and eye["head 15 cm left"][0] == -0.15 and eye["head 10 cm up"][1] == -0.10
    left, right = eye["15° from the left"], eye["15° from the right"]
    assert left[0] < -0.4 and right[0] > 0.4 and np.allclose([np.linalg.norm(e - [0, 0, 2]) for e in (left, right)], 2)
    for name in ("15° from the left", "15° from the right"):                 # it looks at the subject
        assert np.allclose(np.array(places[name]["c2w"])[:3, 2], ([0, 0, 2] - eye[name]) / 2)
    c = places["the photo"]
    assert (c["width"], c["height"]) == (480, 360) and np.isclose(c["fx"], 450) and c["cx"] == 240


def test_a_sheet_without_the_renderer(tmp_path):
    """The app draws it itself: something near moves against what is far."""
    from PIL import Image

    from helpers import make_scene

    wall = load_scene(make_scene(tmp_path / "wall.ply"))
    n = 400
    xs, ys = (g.ravel() for g in np.meshgrid(np.linspace(-0.1, 0.1, 20), np.linspace(-0.1, 0.1, 20)))
    near = np.stack([xs, ys, np.full(n, 1.0)], 1).astype(np.float32)
    both = GaussianScene(np.concatenate([wall.means, near]), np.concatenate([wall.scales, np.full((n, 3), 0.008, np.float32)]),
                         np.concatenate([wall.quats, wall.quats[:n]]), np.ones(len(wall) + n, np.float32),
                         np.concatenate([wall.colors, np.ones((n, 3), np.float32)]), cameras=wall.cameras)
    runtimes, said = FakeRuntimes(), []
    runtimes.missing = {"render-cu124"}
    path = views_sheet(BackendContext(None, runtimes), tmp_path / "x.ply", both, 1.0, tmp_path, tmp_path / "sheet.png", "none.py", said.append)
    page = np.asarray(Image.open(path)).astype(int)
    h, w = 60, 80
    assert page.shape == ((h + 18) * 2, w * 3, 3) and "without the graphics card" in said[0]

    def white_at(col, row):
        tile = page[row * (h + 18) + 18: (row + 1) * (h + 18), col * w: (col + 1) * w]
        return np.flatnonzero((tile.min(2) > 200).sum(0) > 3).mean()
    middle = white_at(0, 0)
    assert abs(middle - w / 2) < 2 and white_at(1, 0) > middle + 6 and white_at(2, 0) < middle - 6       # head to the left: it moves right
