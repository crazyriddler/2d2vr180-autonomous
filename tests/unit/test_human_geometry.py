"""workers/human_geometry.py: the parts that need no network."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers"))


def test_people_shape_is_fused_inside_their_outline_at_the_scene_distance():
    """A 'face' whose scene depth is flat (as monocular depth flattens noses) gets the human model's relief, at the scene's
    own distance, blended over a few pixels inside the outline; outside nothing changes."""
    from human_geometry import crop_box, fuse_people, inner_weight

    h, w = 120, 100
    ys, xs = np.mgrid[0:h, 0:w]
    person = (xs - 50) ** 2 / 30 ** 2 + (ys - 60) ** 2 / 45 ** 2 < 1
    scene = np.where(person, 2.4, 5.0)                                   # flat person 2.4 m away
    nose = 0.04 * np.exp(-((xs - 50) ** 2 + (ys - 55) ** 2) / 60.0)
    human = np.where(person, 2.0 - nose, np.nan)                          # relief, but 2 m away
    fused, ratio = fuse_people(scene, np.ones((h, w), bool), human, person)
    assert ratio == pytest.approx(1.2, rel=0.01)                          # scene puts them 1.2x as far
    assert np.allclose(fused[~person], 5.0)
    relief = fused[55, 50] - fused[55, 32]
    assert relief == pytest.approx(-0.04 * 1.2, rel=0.15)                 # the nose sticks out (scaled)
    wgt = inner_weight(person, 6)
    assert wgt[~person].max() == 0 and wgt[60, 50] == 1.0 and 0 < wgt[60, 21] < 1
    box = crop_box(person)
    y0, y1, x0, x1 = box
    assert y0 <= 15 and y1 >= 105 and x0 <= 20 and x1 >= 80
    assert abs((x1 - x0) / (y1 - y0) - 0.75) < 0.05                       # the network's 3:4 aspect
    assert crop_box(np.zeros((50, 50), bool)) is None
