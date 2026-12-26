"""workers/metric_depth.py: joining several measurements of a photo, choosing its lens, and which way surfaces face."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers"))
import metric_depth as md  # noqa: E402


def wall(h=40, w=50):
    """A wall 3 m away with 1 cm bumps."""
    v, u = np.mgrid[0:h, 0:w].astype(float)
    return 3.0 + 0.1 * u / w + 0.01 * np.sin(u / 2.0) * np.sin(v / 2.0)


def test_passes_are_joined_by_their_median_at_the_same_size():
    truth, column = wall(), np.arange(50)[None, :] == 10
    middle, spread = md.combine_passes([truth, truth * 1.05, truth * 0.97 + 0.3 * column])            # the last one has an error
    assert np.abs(middle - truth)[:, 12:].max() < 0.02 and np.abs(middle - truth)[:, 10].max() < 0.02
    assert np.nanmax(spread[:, 10]) > 0.03 > np.nanmax(spread[:, 12:])
    holes = [truth.copy() for _ in range(3)]
    holes[0][:5], holes[1][:5], holes[2][:3] = np.nan, np.nan, np.nan
    middle, spread = md.combine_passes(holes)
    assert np.isnan(middle[:3]).all() and np.allclose(middle[3:], truth[3:]) and np.isnan(spread[:5]).all() and np.isfinite(spread[5:]).all()
    one, spread = md.combine_passes([truth])
    assert np.allclose(one, truth) and np.isnan(spread).all()


def test_the_lens_is_checked():
    assert md.lens_choice(65.0, {"MoGe": 66.0, "Sapiens2": 64.5})[:2] == (65.0, "EXIF")
    fov, src, note = md.lens_choice(65.0, {"MoGe": 40.0, "Sapiens2": 41.0})                            # a 1.6x crop
    assert src.startswith("models") and fov == pytest.approx(40.5) and "65.0" in note and "MoGe 40.0°" in note
    assert md.lens_choice(65.0, {"MoGe": 40.0, "Sapiens2": 60.0})[0] == 65.0                          # they do not agree: EXIF
    assert md.lens_choice(65.0, {"MoGe": 40.0, "Sapiens2": None})[0] == 65.0                          # one alone is not enough
    fov, src, _ = md.lens_choice(None, {"MoGe": 50.0, "Sapiens2": 54.0})
    assert src == "models" and fov == pytest.approx(52.0)
    assert md.lens_choice(None, {"MoGe": 50.0, "Sapiens2": 90.0})[:2] == (50.0, "model")
    assert md.lens_choice(None, {"MoGe": 50.0, "Sapiens2": None})[0] == 50.0 and md.lens_choice(None, {})[0] is None


def test_which_way_a_surface_faces():
    h, w, f = 60, 80, 70.0
    u, v = (np.arange(w) + 0.5 - w / 2) / f, (np.arange(h) + 0.5 - h / 2) / f
    n = np.array([0.3, -0.2, -1.0]) / np.linalg.norm([0.3, -0.2, -1.0])                               # a tilted plane 2 m away
    depth = 2.0 * n[2] / (n[0] * u[None] + n[1] * v[:, None] + n[2])
    got = md.normals_from_depth(depth, f)
    assert np.allclose(got[1:-1, 1:-1], n, atol=1e-6) and np.isnan(got[0]).all()
    K = np.array([[f, 0, 40], [0, f, 30], [0, 0, 1]])
    assert md.fov_of(K, w) == pytest.approx(2 * np.degrees(np.arctan(40 / 70)))
