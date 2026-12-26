"""Splats that move with the body: the handles on the skin, hanging points from them, and the learned corrections."""

import body_motion as bm
from imaginary_card import DEV
import numpy as np
import people
import pytest
import torch


@pytest.fixture(scope="module")
def clip():
    """Nine frames: both arms open, the trunk leans and the person walks. (surface (F,V,3), faces, data)"""
    surface = []
    for i in range(9):
        v, faces = people.skin(people.skeleton(arm=0.1 + 0.1 * i, lean=0.03 * i), rings=12, sides=12)
        surface.append(v + [0.03 * i, 0, 0.01 * i])
    surface = np.array(surface)
    return surface, faces, bm.handles(surface, faces, count=250)


def test_rotations_and_quaternions():
    g = np.random.default_rng(0)
    q = g.normal(size=(200, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    from gs_render import rotation

    R = rotation(torch.tensor(q)).numpy()
    back = bm.quaternion(R)
    assert np.allclose(np.abs((back * q).sum(1)), 1, atol=1e-9)
    a = g.normal(size=(200, 24, 3))
    a -= a.mean(1, keepdims=True)
    assert np.allclose(bm.kabsch(a, a @ np.swapaxes(R, 1, 2)), R, atol=1e-9)
    p, r = torch.tensor(q[:100]), torch.tensor(q[100:])
    v = torch.tensor(g.normal(size=(100, 3)))
    assert torch.allclose(bm.turned(bm.after(p, r), v), (rotation(p) @ rotation(r) @ v[..., None])[..., 0], atol=1e-9)
    w = torch.tensor([[0.02, -0.3, 0.1]], dtype=torch.float64)
    exact = torch.linalg.matrix_exp(torch.tensor([[0, -0.1, -0.3], [0.1, 0, -0.02], [0.3, 0.02, 0]], dtype=torch.float64))
    assert torch.allclose(rotation(bm.small_turn(w))[0], exact, atol=2e-5)


def test_the_corrections_are_smooth_in_time():
    for count in (1, 2, 5):
        for x in np.linspace(0, max(0, count - 1), 7):
            assert sum(w for _, w in bm.spline(float(x), count)) == pytest.approx(1)
    line = np.arange(6.0)                                       # inside the clip a straight line stays a straight line
    assert [sum(line[k] * w for k, w in bm.spline(x, 6)) for x in (1.0, 2.25, 3.5)] == pytest.approx([1, 2.25, 3.5])


def test_points_follow_the_skin(clip):
    surface, _, data = clip
    motion, skin = bm.Motion(data, DEV, torch), torch.tensor(surface, dtype=torch.float32, device=DEV)
    x = skin[0]
    nodes, weights, home, far = motion.bind(x, x, 0)
    assert far.max() < 1e-3 and torch.allclose(weights.sum(1), torch.ones(len(x)))
    q, turns = torch.tensor([[1.0, 0, 0, 0]], device=DEV).expand(len(x), 4), []
    for f in (0, 4, 8):
        place, turn, _ = motion.at(f)
        moved, spun = motion.carry(home, q, nodes, weights, place, turn)
        error = (moved - skin[f]).norm(dim=1)
        assert error.mean() < 0.002 and error.quantile(0.98) < 0.02, f
        assert torch.allclose(spun.norm(dim=1), torch.ones(len(x)), atol=1e-5)
        turns.append(spun.detach())
    # the arm really moved, and the splats on it turned with it
    assert (skin[8] - skin[0]).norm(dim=1).max() > 0.3
    assert (2 * (turns[0] * turns[2]).sum(1).abs().clamp(max=1).acos()).max() > 0.6


def test_a_hand_on_the_leg_stays_a_hand(clip):
    """Points of the hand hang from the arm although the thigh is nearer than the elbow."""
    points = people.skeleton(arm=0.0)
    surface, faces = people.skin(points, rings=12, sides=12)
    shift = np.zeros_like(surface)
    N, bars = people.order(), [(a, b) for a, b, _ in people.BARS]
    per = 12 * 12
    arm = np.concatenate([np.arange(per) + per * i for i, (a, b) in enumerate(bars) if a.startswith("left-") and
                          (a.endswith("shoulder") and b == "left-elbow" or b == "left-wrist")])
    leg = np.arange(per) + per * bars.index(("left-hip", "left-knee"))
    shift[arm] = [points[N["left-hip"]][0] + 0.09 - points[N["left-wrist"]][0], 0, 0]
    data = bm.handles((surface + shift)[None], faces, count=250)
    on = np.linalg.norm((surface + shift)[:, None] - data["place"][0][None], axis=2).argmin(0)        # skin under each handle
    first = np.isin(on[data["nodes"][arm][:, :6]], leg)
    assert not first.any()


def test_corrections_reach_the_splats(clip):
    surface, _, data = clip
    motion = bm.Motion(data, DEV, torch)
    x = torch.tensor(surface[4], dtype=torch.float32, device=DEV)
    nodes, weights, home, _ = motion.bind(x, x, 4)
    q = torch.tensor([[1.0, 0, 0, 0]], device=DEV).expand(len(x), 4)
    before, _ = motion.carry(home, q, nodes, weights, *motion.at(4)[:2])
    # everything one centimetre to the side: no strain, and only where asked
    with torch.no_grad():
        for value in motion.learned["real_shift"]:
            value[:] = torch.tensor([0.01, 0, 0])
    place, turn, extra = motion.at(4, real=True)
    after, _ = motion.carry(home, q, nodes, weights, place, turn)
    assert torch.allclose(after - before, torch.tensor([0.01, 0, 0]).expand(len(x), 3), atol=1e-5)
    assert torch.allclose(motion.carry(home, q, nodes, weights, *motion.at(4)[:2])[0], before)
    assert motion.strain(4, extra) < 1e-6
    # one handle on its own pulls at its neighbours, and the error flows back to it
    with torch.no_grad():
        for value in motion.learned["shift"]:
            value[7] = torch.tensor([0, 0.02, 0])
    place, turn, extra = motion.at(4)
    strain = motion.strain(4, extra)
    assert strain > 3e-4
    (strain + motion.carry(home, q, nodes, weights, place, turn)[0].square().sum()).backward()
    assert motion.learned["shift"][1].grad[7].abs().sum() > 0 and motion.learned["spin"][1].grad.abs().sum() > 0


def test_a_photo_is_a_clip_of_one_frame():
    surface, faces = people.skin(people.skeleton())
    data = bm.handles(surface[None], faces, count=100)
    motion = bm.Motion(data, DEV, torch)
    assert motion.frames == 1 and all(len(v) == 1 for v in motion.learned.values())
    x = torch.tensor(surface, dtype=torch.float32, device=DEV) * 1.05
    nodes, weights, home, _ = motion.bind(x, torch.tensor(surface, dtype=torch.float32, device=DEV), 0)
    assert torch.allclose(home, x, atol=1e-5)
