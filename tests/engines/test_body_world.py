"""workers/body_world.py with a mannequin: the vertical, the steady body, the stage and the cameras around it."""

import math

import numpy as np
import pytest

pytest.importorskip("fdanyone")

import body_world as bw  # noqa: E402
import people  # noqa: E402

LENS = np.array([[1500.0, 0, 540], [0, 1500.0, 960], [0, 0, 1]])         # a phone held upright, 1080x1920


def angle(a, b):
    return math.degrees(math.acos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def clip(n=121, yaw=0.0, pitch=0.0, walk=(0, 0, 0), distance=3.0, **pose):
    """The mannequin before a camera: points and skin in the camera's frame, triangles, the camera."""
    w2c = people.filmed_from(yaw, pitch, distance)
    p = people.skeleton(**pose)
    v, tri = people.skin(p)
    step = np.linspace(0, 1, n)[:, None, None] * np.array(walk, float)
    return people.move(w2c, p + step), people.move(w2c, v + step), tri, w2c


def outline(surface, tri, K=LENS, size=(1920, 1080)):
    return np.stack([bw.silhouette(s, tri, K, np.eye(4), *size) for s in surface]).astype(np.uint8) * 255


# ---- up

@pytest.mark.parametrize("pose, where", [({}, "the standing body"), ({"knee": 1.57, "hip": 1.57}, "the trunk")])
@pytest.mark.parametrize("pitch", [0, 25, -10])
def test_up_from_the_body(pose, where, pitch):
    points, _, _, w2c = clip(3, 20, pitch, **pose)
    up, sure, source = bw.body_up(points)
    assert source == where and angle(up, w2c[:3, 1]) < 2 and sure < 20


def test_up_from_floors_and_walls_corrects_a_leaning_body():
    rng = np.random.default_rng(0)
    points, _, _, w2c = clip(3, 30, 18, knee=1.57, hip=1.57, lean=0.35)
    first, sure, _ = bw.body_up(points)
    true = w2c[:3, 1]
    assert angle(first, true) > 8
    world = np.concatenate([np.tile([0, 1.0, 0], (3000, 1)), np.tile([0.6, 0, 0.8], (3000, 1)), np.tile([0.8, 0, -0.6], (1000, 1)),
                            rng.normal(size=(4000, 3))]) + rng.normal(0, 0.04, (11000, 3))
    up, share = bw.vertical(world @ w2c[:3, :3].T, first, sure)
    assert angle(up, true) < 1 and share > 0.5
    # one wall only: it does not say everything; what it leaves open comes from the first idea
    wall = (np.tile([0, 0, 1.0], (5000, 1)) + rng.normal(0, 0.02, (5000, 3))) @ w2c[:3, :3].T
    one, _ = bw.vertical(wall, first, sure)
    assert abs(angle(one, w2c[:3, 2]) - 90) < 1 and angle(one, first) < 20
    # nothing level nor plumb
    assert bw.vertical(rng.normal(size=(5000, 3)), first, sure)[0] is None
    assert bw.vertical(np.zeros((0, 3)), first, sure)[0] is None


# ---- a steady body

def test_a_trembling_body_is_steadied_and_keeps_its_shape():
    rng = np.random.default_rng(1)
    points, surface, _, _ = clip(121, 10, walk=(0.6, 0, 0.3))
    size = 1 + rng.normal(0, 0.03, (121, 1, 1))                          # another size and distance in every frame
    noisy = points * size + rng.normal(0, 0.008, (121, 1, 1)) * [0, 0, 1] * points[:, :, 2:]
    skin = surface * size + (noisy - points * size).mean(1, keepdims=True)
    flip = 60
    noisy[flip] = noisy[flip] + rng.normal(0, 0.3, (70, 3))
    out, out_skin, report = bw.steady(noisy, skin, 30)
    wrong = np.linalg.norm(noisy - points, axis=2).mean()
    left = np.linalg.norm(out - points, axis=2)
    assert wrong > 0.06 and left.mean() < wrong / 4 and left[flip].mean() < 0.05
    assert report["frames_repaired"] == 1 and report["size_changed_pct"] > 3
    shake = lambda x: np.abs(np.diff(x[:, :, 2].mean(1), 2)).mean()          # noqa: E731
    assert shake(out) < shake(noisy) / 20 and shake(out_skin) < shake(skin) / 20
    one = bw.steady(points[:1], surface[:1], 30)
    assert one[0] is not None and np.array_equal(one[0], points[:1])


# ---- the stage

@pytest.mark.parametrize("yaw, pitch", [(0, 0), (40, 15), (-120, -8)])
def test_the_stage_is_level_and_the_filming_camera_is_found_on_it(yaw, pitch):
    points, surface, _, w2c = clip(4, yaw, pitch)
    s = bw.Stage(points, surface, w2c[:3, 1], 30)
    on = s.place(points)
    assert np.allclose(on[0], people.skeleton() - people.skeleton()[bw.at("left-hip", "right-hip")].mean(0) * [1, 0, 1]
                       - [0, people.skin(people.skeleton())[0][:, 1].min(), 0], atol=1e-6)
    assert s.place(surface)[..., 1].min() == pytest.approx(0, abs=1e-9)
    assert np.allclose(people.move(s.camera(2), on[2]), points[2], atol=1e-9)
    assert bw.around(s.eye(), on[0].mean(0) * [0, 1, 0]) == pytest.approx(yaw, abs=1.0)
    assert not s.follows and np.linalg.det(s.R) == pytest.approx(1)


def test_the_stage_goes_with_a_person_who_walks():
    points, surface, _, w2c = clip(121, 90, 0, walk=(0, 0, 2.5), distance=5.0)
    s = bw.Stage(points, surface, w2c[:3, 1], 30)
    on = s.place(points)
    path = bw.middle(on, "hip")[:, [0, 2]]
    assert s.follows and np.abs(path).max() < 0.05 and s.travel > 1
    for k in (0, 60, 120):
        assert np.allclose(people.move(s.camera(k), on[k]), points[k], atol=1e-9)


# ---- the cameras

def rig(yaw=0.0, pitch=0.0, coverage=(24, [15], 360), K=LENS, n=3, size=(1920, 1080), **pose):
    points, surface, tri, w2c = clip(n, yaw, pitch, **pose)
    s = bw.Stage(points, surface, w2c[:3, 1], 30)
    on, on_skin = s.place(points), s.place(surface)
    plan = bw.plan(*coverage, bw.around(s.eye(), on_skin.mean((0, 1))))
    masks = outline(surface, tri, K, size)
    return s, on, on_skin, tri, plan, *bw.cameras(on, on_skin, points, points, K, masks, plan)


def test_a_ring_starts_in_front_and_shows_the_whole_body():
    s, on, skin, tri, plan, targets, first, notes = rig(35)
    assert len(targets) == 24 and len(first) == 6 and notes["input_framing"]["label"] == "full_body"
    assert [round(c.yaw_degrees) for c in first] == [60, 135, 210, 285, 0, 180]
    for c in (*targets, *first):
        r = bw.as_record(c)
        m = bw.silhouette(skin[0], tri, r["K"], np.array(r["w2c"]), 1280, 704)
        assert m.any() and not (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
        rows = np.flatnonzero(m.any(1))
        assert 0.6 < (rows[-1] - rows[0]) / 1280 < 0.95
    # in front: their left hand at the right of the picture; from their right side (yaw 90) the right hand is nearer
    left, right = bw.at("left-wrist", "right-wrist")
    see = lambda c: people.move(np.array(c.world_to_camera), on[0])                 # noqa: E731
    assert see(targets[0])[left, 0] > 0.2 > -0.2 > see(targets[0])[right, 0]
    assert see(targets[6])[right, 2] < see(targets[6])[left, 2] - 0.3


@pytest.mark.parametrize("yaw", [0, 50, -150])
def test_an_arc_is_centred_on_the_filming_camera(yaw):
    s, on, skin, tri, plan, targets, first, _ = rig(yaw, coverage=(6, [15], 180))
    turns = np.array([c.yaw_degrees for c in targets])
    assert np.allclose((turns - yaw + 180) % 360 - 180, [-90, -54, -18, 18, 54, 90], atol=1.5)
    assert first == () and plan.num_target_views == 6
    # a camera of the arc in the filming direction sees what was filmed
    plan12 = bw.plan(12, [0, 30], 180, yaw)
    assert plan12.num_target_views == 24 and plan12.enable_rcp
    turns = np.array([v.yaw for v in plan12.target_views if v.layer_index == 0])
    assert np.allclose(((turns - yaw + 180) % 360 - 180)[[0, -1]], [-90, 90], atol=1)


def test_a_half_body_picture_is_continued_as_a_half_body():
    K = np.array([[2600.0, 0, 540], [0, 2600.0, 900], [0, 0, 1]])       # closer, down to the thighs
    s, on, skin, tri, plan, targets, _, notes = rig(0, K=K, coverage=(6, [15], 180), size=(1200, 1080))
    assert notes["input_framing"]["label"] == "half_body"
    m = bw.silhouette(skin[0], tri, targets[2].K, np.array(targets[2].world_to_camera), 1280, 704)
    assert m[-1].any() and not m[0].any()


@pytest.mark.parametrize("pose, walk", [({}, 0.0), ({"knee": 1.57, "hip": 1.57}, 0.0), ({"arm": 1.5}, 0.0), ({"arm": 0.6}, 0.35)])
@pytest.mark.parametrize("coverage", [(12, [15], 360), (12, [0, 30], 180)])
def test_the_whole_body_stays_in_every_picture(pose, walk, coverage):
    points, surface, tri, w2c = clip(9, 0, distance=4.0, walk=(walk, 0, 0), **pose)
    s = bw.Stage(points, surface, w2c[:3, 1], 30)
    on, skin = s.place(points), s.place(surface)
    targets, first, notes = bw.cameras(on, skin, points, points, LENS, outline(surface, tri), bw.plan(*coverage, 0))
    tall = []
    for c in (*targets, *first):
        xy = bw.project(people.move(np.array(c.world_to_camera), skin), np.array(c.K))
        assert (xy.min((0, 1)) > 0).all() and (xy.max((0, 1)) < [704, 1280]).all()
        tall.append(np.ptp(xy[..., 1], axis=1).max() / 1280)
    assert notes["radius"] <= 1.31 * notes["released_radius"]
    if not walk and "arm" not in pose:
        assert max(tall) > 0.7                          # not smaller than needed


def test_the_drawings_are_the_released_ones():
    from fdanyone.geometry.cameras import project_points
    from fdanyone.skeleton.renderer import estimate_body_height, projected_body_scales, render_goliath40

    s, on, _, _, _, targets, _, _ = rig(20)
    tall, c = estimate_body_height(on, bw.names()), targets[5]
    mine = bw.draw(on, bw.as_record(c), tall)(1)
    xy, z, _ = project_points(on[1], c)
    K = np.array(c.K)
    theirs = render_goliath40(xy, z, np.ones(70, np.float32), canvas_height=1280, canvas_width=704, output_height=1920,
                              output_width=1056, body_scale_px=float(projected_body_scales(
                                  z[None], bw.names(), tall, float(np.sqrt(K[0, 0] * K[1, 1])))[0]))
    assert mine.shape == (1920, 1056, 3)
    # only the colours at half resolution differ, at the borders of the lines
    differ = np.abs(mine.astype(int) - theirs.astype(int)).max(2)
    assert np.median(differ[theirs.any(2)]) <= 3 and (differ > 3).mean() < 0.02


# ---- the picture

def test_the_crop_stays_or_follows():
    points, surface, tri, _ = clip(3)
    masks = outline(surface, tri)
    c = bw.source_crops(masks, 30)
    assert len({(k.top, k.left, k.height, k.width) for k in c}) == 1 and c[0].height / c[0].width == pytest.approx(1280 / 704, abs=0.01)
    y0, y1, x0, x1 = (f(np.flatnonzero(masks[0].any(a))) for a in (1, 0) for f in (min, max))
    assert c[0].top <= y0 and c[0].top + c[0].height > y1 and c[0].left <= x0 and c[0].left + c[0].width > x1
    # across a wide picture
    wide = np.zeros((60, 540, 960), np.uint8)
    for k in range(60):
        wide[k, 200:420, 60 + 12 * k:130 + 12 * k] = 255
    c = bw.source_crops(wide, 30)
    assert len({(k.height, k.width) for k in c}) == 1 and c[0].height < 300
    for k, crop in enumerate(c):
        assert crop.left <= 60 + 12 * k and crop.left + crop.width >= 130 + 12 * k and crop.top <= 200 and crop.top + crop.height >= 420
    assert all(np.array_equal(a.left, b.left) for a, b in zip(bw.source_crops(np.zeros_like(wide), 30), bw.source_crops(np.zeros_like(wide), 30)))


def test_one_person_is_followed_among_several():
    masks = np.zeros((10, 200, 400), bool)
    for k in range(10):
        masks[k, 40:180, 170 + 5 * k:230 + 5 * k] = True                 # the main one walks to the right
        masks[k, 60:180, 340:380] = k < 8                                  # someone else leaves
        masks[k, 100:110, 170 + 5 * k:230 + 5 * k] = False                # behind a railing: one body, two pieces
    masks[4] = False                                                       # nobody is found in one frame
    said = []
    mine, most = bw.main_person(masks, said.append)
    assert most == 2 and "1 of 10" in said[0]
    for k in range(10):
        if k != 4:
            assert mine[k, 50, 200 + 5 * k] and mine[k, 170, 200 + 5 * k] and not mine[k, 100, 360]
    assert bw.main_person(np.zeros((3, 50, 50), bool)) == (None, 0)


def test_the_outline_keeps_what_the_person_holds_and_no_one_else():
    alpha = np.zeros((300, 500), np.uint8)
    alpha[50:250, 100:180] = 255          # the person…
    alpha[120:140, 180:230] = 255         # …with something in the hand
    alpha[60:250, 230:300] = 255          # someone who touches it
    alpha[200:240, 400:440] = 255         # a dog further away
    alpha[40:50, 100:180] = 90            # hair
    person, others = np.zeros((300, 500), bool), np.zeros((300, 500), bool)
    person[60:240, 110:170] = True
    others[70:240, 240:290] = True
    out = bw.only_this_one(alpha, person, others)
    assert out[100, 140] == 255 and out[130, 195] == 255 and out[45, 140] == 90
    assert not out[:, 235:].any()
    assert bw.only_this_one(alpha, person, np.zeros_like(others))[100, 260] == 255
    assert not bw.only_this_one(alpha, np.zeros_like(person), others).any()
