"""The first solid carved out of the outlines, its colours, and what the other cameras do not confirm."""

import body_world as bw
import hull
import numpy as np
import people
import pytest
import torch

H, W = 320, 176
K = np.array([[300.0, 0, W / 2], [0, 300, H / 2], [0, 0, 1]])


def shoot(surface, faces, yaw, pitch=10, paint=None):
    w2c = people.filmed_from(yaw, pitch, distance=2.4, height=0.9)
    alpha = torch.tensor(bw.silhouette(surface, faces, K, w2c, H, W), dtype=torch.float32)
    shot = {"alpha": alpha, "K": torch.tensor(K, dtype=torch.float32), "w2c": torch.tensor(w2c, dtype=torch.float32),
            "width": W, "height": H}
    if paint is not None:
        shot["rgb"] = alpha[..., None] * torch.tensor(paint)
    return shot


@pytest.fixture(scope="module")
def body():
    return people.skin(people.skeleton(arm=0.5), rings=12, sides=14)


@pytest.fixture(scope="module")
def shots(body):
    # seen from the front half the person is red, from behind blue
    return [shoot(*body, yaw, paint=[0.9, 0.1, 0.1] if abs((yaw + 180) % 360 - 180) < 80 else [0.1, 0.1, 0.9])
            for yaw in range(0, 360, 30)]


def test_the_solid_holds_the_body_and_little_more(body, shots):
    skin = torch.tensor(body[0], dtype=torch.float32)
    block = hull.solid(skin, shots, voxel=0.015)
    x, n = hull.surface(block)
    assert 1500 < len(x) < 40000 and torch.allclose(n.norm(dim=1), torch.ones(len(x)), atol=1e-3)
    # all of the skin is inside it or on its surface…
    at = ((skin - block["low"]) / block["voxel"]).round().long()
    grown = torch.nn.functional.max_pool3d(block["full"].float()[None, None], 3, 1, 1)[0, 0] > 0
    assert grown[tuple(at.T)].float().mean() > 0.99
    # …and its surface is seldom far from the skin
    d = torch.cdist(x, skin).amin(1)
    assert d.median() < 0.02 and d.quantile(0.95) < 0.07
    # it faces outwards: a step that way leaves the solid, a step back stays in it
    at = lambda p: block["full"][tuple(((p - block["low"]) / block["voxel"]).round().long().T)]        # noqa: E731
    assert at(x + 0.03 * n).float().mean() < 0.05 and at(x - 0.015 * n).float().mean() > 0.95


def test_colours_come_from_the_cameras_that_see_each_side(body, shots):
    skin = torch.tensor(body[0], dtype=torch.float32)
    x, n = hull.surface(hull.solid(skin, shots, voxel=0.015))
    colours, weight = hull.paint(x, n, shots, 0.015)
    front, back = n[:, 2] > 0.8, n[:, 2] < -0.8
    assert (weight[front] > 0).float().mean() > 0.9
    assert colours[front, 0].median() > 0.8 and colours[back, 2].median() > 0.8
    assert (colours[front, 2] < 0.3).float().mean() > 0.95 and (colours[back, 0] < 0.3).float().mean() > 0.95


def test_what_one_camera_adds_or_misses_is_doubted(body, shots):
    skin = torch.tensor(body[0], dtype=torch.float32)
    wrong = [dict(s) for s in shots]
    chair, gone = wrong[3]["alpha"].clone(), wrong[7]["alpha"].clone()
    chair[180:240, 120:165] = 1                                     # something next to the person
    feet = int(gone.nonzero()[:, 0].max())
    gone[feet - 40:] = 0                                            # an outline that lost the feet
    wrong[3]["alpha"], wrong[7]["alpha"] = chair, gone
    block = hull.solid(skin, wrong, voxel=0.015)
    d = hull.doubts(block, wrong[3], margin=3)
    assert d[185:235, 130:160].float().mean() > 0.95 and d.sum() < 1.2 * 60 * 45
    d = hull.doubts(block, wrong[7], margin=3)
    assert d[feet - 30:feet - 8].any() and d[:feet - 45].sum() < 60
    # the good ones are hardly touched
    assert max(float(hull.doubts(block, s, margin=3).sum() / s["alpha"].sum()) for i, s in enumerate(wrong) if i not in (3, 7)) < 0.03


def test_a_half_circle_still_closes_the_body(body):
    """With cameras on the front half only, those at the sides say where the back is."""
    skin = torch.tensor(body[0], dtype=torch.float32)
    some = [shoot(*body, yaw) for yaw in range(-90, 91, 18)]
    x, _ = hull.surface(hull.solid(skin, some, voxel=0.015))
    assert torch.cdist(x, skin).amin(1).quantile(0.95) < 0.09


def test_what_no_picture_shows_is_left_out(body):
    """A picture from the waist up gives a person from the waist up."""
    skin = torch.tensor(body[0], dtype=torch.float32)
    close = []
    for yaw in range(0, 360, 40):
        s = shoot(*body, yaw, 0)
        s["alpha"] = s["alpha"][:H // 2]
        s["height"] = H // 2
        close.append(s)
    x, _ = hull.surface(hull.solid(skin, close, voxel=0.02))
    assert x[:, 1].min() > 0.7 and x[:, 1].max() > 1.5
