"""The learning of the splats of a person: its pieces, and a small photo learned from views around the mannequin."""

import random
from types import SimpleNamespace

import body_motion as bm
import gs_render
from imaginary_card import DEV
import numpy as np
import people
import pytest
import torch
import train_person as tp

H, W = 144, 80
K = np.array([[185.0, 0, W / 2], [0, 185, H / 2], [0, 0, 1]])
SHIFT = (0.025, 0.0, 0.0)           # how far from the body model the camera really filmed the person


def T(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=DEV)


def box(a):
    r, c = np.nonzero(a.any(1))[0], np.nonzero(a.any(0))[0]
    return int(r[0]), int(c[0]), int(r[-1]) + 1, int(c[-1]) + 1


@pytest.fixture(scope="module")
def scene():
    surface, faces = people.skin(people.skeleton(arm=0.5), rings=14, sides=14)
    paint = people.painted(surface, faces)
    yaws, cams, pics, depth = [5, *range(0, 360, 45)], [], [], []
    for i, yaw in enumerate(yaws):
        w2c = people.filmed_from(yaw, 10, distance=2.4, height=0.9)
        rgb, a, d = people.picture(paint, surface, faces, K, w2c, H, W, SHIFT if i == 0 else (0, 0, 0))
        cams.append(tp.Camera(K, w2c, W, H, [0], DEV))
        pics.append((torch.tensor(rgb), torch.tensor(a), box(a > 127)))
        depth.append(torch.tensor(d) * (1.03 if i % 2 else 0.98))              # their sizes are only roughly right
    return {"surface": surface, "faces": faces, "paint": paint, "cams": cams, "pics": pics, "depth": depth}


def shots(scene, which=None):
    return [c.shot(0, p[0].to(DEV).float() / 255, p[1].to(DEV).float() / 255) | {"depth": d.to(DEV)} for i, (c, p, d) in
            enumerate(zip(scene["cams"], scene["pics"], scene["depth"])) if which is None or i in which]


def begin(scene, count=1500, which=None, voxel=0.02):
    key, skin = f"start {count} {which}", T(scene["surface"])
    if key not in scene:
        torch.manual_seed(0)
        scene[key] = bm.handles(scene["surface"][None], scene["faces"], count=150), *tp.first_splats(
            skin, shots(scene, which), count, voxel, agree=0.85)
    handles, first, block = scene[key]
    motion = bm.Motion(handles, DEV, torch)
    nodes, weights, home, _ = motion.bind(first["x"], skin, 0)
    return tp.Person(dict(first, home=home, nodes=nodes, weights=weights), motion), block, skin


def quality(person, scene, yaw, real=False):
    w2c = people.filmed_from(yaw, 10, distance=2.4, height=0.9)
    rgb, a, _ = people.picture(scene["paint"], scene["surface"], scene["faces"], K, w2c, H, W, SHIFT if real else (0, 0, 0))
    want = T(rgb) / 255 * (T(a) / 255)[..., None]
    with torch.no_grad():
        m, q, _ = person.place(0, real)
        out, cover, _ = gs_render.render(m, q, person.splats["size"].exp(), person.opacity(0), person.colours(0), T(K), T(w2c), H, W)
    there = (T(a) > 5) | (cover > 0.02)
    return float(-10 * torch.log10(((out - want)[there] ** 2).mean()))


def test_the_first_splats_are_on_the_surface(scene):
    person, _, skin = begin(scene, 3000)
    x, p = person.place(0, False)[0].detach(), scene["paint"]
    true = T((scene["surface"][scene["faces"][p["pick"]]] * p["w"][..., None]).sum(1))
    d = torch.cdist(x, true).amin(1)
    assert d.median() < 0.02 and d.quantile(0.95) < 0.05 and torch.cdist(true, x).amin(1).quantile(0.75) < 0.03
    # flat, along the surface; red in front and blue behind
    size = person.splats["size"].exp()
    assert torch.allclose(size[:, 2] / size[:, 0], torch.tensor(0.3)) and size[:, 0].median() < 0.02
    front, back = x[:, 2] > skin[:, 2].max() - 0.12, x[:, 2] < skin[:, 2].min() + 0.08
    colour = person.splats["colour"]
    assert (colour[front, 0] > colour[front, 2]).float().mean() > 0.9 and (colour[back, 2] > colour[back, 0]).float().mean() > 0.9
    # the filmed side has about three times as many
    assert 1.5 < (x[:, 2] > 0.02).sum() / (x[:, 2] < -0.02).sum() < 4.5


def test_a_photo_is_learned(scene):
    person, _, _ = begin(scene)
    before = [quality(person, scene, y, r) for y, r in ((5, True), (112, False), (200, False))]
    trainer = tp.Trainer(person, scene["cams"], lambda c, f: scene["pics"][c], 150, relief=lambda c, f: scene["depth"][c].to(DEV), limit=20_000)
    trainer.run()
    after = [quality(person, scene, y, r) for y, r in ((5, True), (112, False), (200, False))]
    assert after[0] > 22 and min(after[1:]) > 20 and all(b > a + 3 for a, b in zip(before, after)), (before, after)
    # the body stands where the film shows it for the film, and where the body model says for the generated views
    moved = (person.place(0, True)[0] - person.place(0, False)[0])[person.filmed > 0.5].detach().median(0).values
    assert 0.5 * SHIFT[0] < moved[0] < 1.2 * SHIFT[0] and moved[1:].abs().max() < 0.01


def test_what_is_doubted_is_not_learned(scene):
    pics = list(scene["pics"])
    rgb, a, _ = (x.clone() if torch.is_tensor(x) else x for x in pics[3])
    a[60:90, :22] = 255                                             # something only this view has, bright green
    rgb[60:90, :22] = torch.tensor([20, 240, 20], dtype=torch.uint8)
    pics[3] = rgb, a, (*pics[3][2][:1], 0, *pics[3][2][2:])
    doubt = torch.zeros(H, W, dtype=torch.bool)
    doubt[55:95, :26] = True
    person, _, _ = begin(scene)

    seems = []

    def looks(a, b):                                                # stands for the network that compares pictures
        seems.append(float((a - b).abs().mean()))
        return (a - b).abs().mean()

    def error(pictures, doubted):
        trainer = tp.Trainer(person, scene["cams"], lambda c, f: pictures[c], 10, doubt=lambda c, f: doubt.to(DEV) if doubted else None,
                             perceptual=looks)
        return float(trainer.look(9, 0, 3, person.place(0, False)[:2], 1, torch.full((3,), 0.5, device=DEV)))

    clean, spoilt, doubted = error(scene["pics"], False), error(pics, False), error(pics, True)
    assert spoilt > clean + 0.03 and doubted < clean + 0.003
    assert seems[1] > seems[0] + 0.01 and seems[2] < seems[0] + 0.001


def test_a_slip_moves_the_drawing(scene):
    """Two pixels to the right and one up, on a piece of the picture, at full size and reduced; nothing at all without a slip."""
    person, _, _ = begin(scene)
    trainer = tp.Trainer(person, scene["cams"], None, 100)
    assert len(trainer.views["slip"]) == 8 and trainer.views["slip"][0].shape == (2, 21, 12)
    for scale, (top, left, h, w) in ((1, (8, 4, 96, 64)), (2, (16, 8, 112, 64))):
        rows, cols = h // scale, w // scale
        y, x = torch.meshgrid(torch.arange(rows, device=DEV) * 1.0, torch.arange(cols, device=DEV) * 1.0, indexing="ij")
        out, cover, depth = torch.stack([x, y, x + y, x - y], 2), 0.01 * x, 2 + 0.01 * y
        same = trainer.slipped(out, cover, depth, 3, 0, (top, left, h, w))
        assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(same, (out, cover, depth))) and abs(same[3]) < 1e-9
        with torch.no_grad():
            trainer.views["slip"][2][0], trainer.views["slip"][2][1] = 2000 / H, -1000 / H                  # thousandths of the height
        bent, over, far, price = trainer.slipped(out, cover, depth, 3, 0, (top, left, h, w))
        inside = slice(2, -2), slice(2, -2)
        assert (bent[..., 0] - x - 2 / scale)[inside].abs().max() < 1e-3 and (bent[..., 1] - y + 1 / scale)[inside].abs().max() < 1e-3
        assert (over - cover - 0.02 / scale)[inside].abs().max() < 1e-4 and price > 0
        assert (far - depth + 0.01 / scale)[inside].abs().max() < 1e-4
        with torch.no_grad():
            trainer.views["slip"][2][:] = 0
    # in a clip there is a net every eight frames, and between two of them a mixture
    clip = SimpleNamespace(device=torch.device(DEV), motion=SimpleNamespace(frames=17))
    trainer = tp.Trainer(clip, scene["cams"], None, 100)
    assert trainer.times == 3 and len(trainer.views["slip"]) == 24
    with torch.no_grad():
        trainer.views["slip"][3 + 1][0] = 2000 / H                                                  # the second camera, eighth frame
    x = (torch.arange(W, device=DEV) * 1.0).expand(H, W)
    for frame, far in ((0, 0), (4, 1), (8, 2), (12, 1), (16, 0)):
        bent = trainer.slipped(x[..., None].repeat(1, 1, 4), x, x, 2, frame, (0, 0, H, W))[0]
        assert (bent[..., 0] - x - far)[:, 3:-3].abs().max() < 1e-3
    assert (trainer.slipped(x[..., None].repeat(1, 1, 4), x, x, 1, 8, (0, 0, H, W))[0][..., 0] - x).abs().max() < 1e-3
    assert trainer.slips() == [0, 2, 0, 0, 0, 0, 0, 0]


def test_it_finds_where_the_views_put_their_details(scene):
    """Every generated view has its details some pixels off, each one elsewhere. The trainer is not told, and finds out how."""
    torch.manual_seed(1)
    y, x = torch.meshgrid((torch.arange(H) + 0.5) / H, (torch.arange(W) + 0.5) / W, indexing="ij")
    smooth = lambda net: torch.nn.functional.interpolate(net[None], (H, W), mode="bicubic", align_corners=True)[0]              # noqa: E731
    pics, moved = scene["pics"][:1], []
    for rgb, a, _ in scene["pics"][1:]:
        off = smooth(1.5 * torch.randn(2, 8, 5))                                                                                # pixels
        full = torch.cat([rgb * (a[..., None] / 255), a[..., None]], 2).permute(2, 0, 1)
        at = torch.stack([x + off[0] / W, y + off[1] / H], -1) * 2 - 1
        full = torch.nn.functional.grid_sample(full[None], at[None], align_corners=False)[0].permute(1, 2, 0)
        alpha = full[..., 3].round().byte()
        pics.append(((full[..., :3] / full[..., 3:].clamp(min=1) * 255).round().clamp(max=255).byte(), alpha, box(alpha.numpy() > 127)))
        moved.append(off)
    torch.manual_seed(0)
    person, _, _ = begin(scene)
    relief = lambda c, f: scene["depth"][c].to(DEV)                                                                             # noqa: E731
    trainer = tp.Trainer(person, scene["cams"], lambda c, f: pics[c], 200, relief=relief, limit=20_000)
    trainer.run()
    for axis in (0, 1):
        said, true = (torch.cat([v[axis][a > 200] for v, (_, a, _) in zip(views, pics[1:])])
                      for views in ([smooth(net.detach().cpu()) for net in trainer.views["slip"]], moved))
        assert np.corrcoef(said, true)[0, 1] > 0.5
    assert all(0.3 < v < 2 for v in trainer.slips())


def test_copies_look_like_the_splat_they_come_from():
    o, n = torch.tensor([0.9, 0.5, 0.99, 0.2]), torch.tensor([2, 5, 3, 1])
    new, shrink = tp.shared(o, n)
    x = torch.linspace(-12, 12, 20001, dtype=torch.float64)
    g = torch.exp(-0.5 * x ** 2)
    for i in range(4):
        mine = 1 - (1 - new[i] * torch.exp(-0.5 * (x / shrink[i]) ** 2)) ** int(n[i])
        assert float(mine.sum() / (o[i] * g).sum()) == pytest.approx(1, abs=0.01)
    assert new[3] == pytest.approx(0.2) and shrink[3] == pytest.approx(1)


def test_faded_splats_are_born_again(scene):
    person, _, _ = begin(scene)
    trainer = tp.Trainer(person, scene["cams"], lambda c, f: scene["pics"][c], 10)
    trainer.who_is_filmed()
    assert 0.3 < person.filmed.mean() < 0.8
    with torch.no_grad():
        person.splats["opacity"][:300] = -9.0
        person.splats["home"][:300] = 50.0
    for v in person.splats.values():
        v.grad = torch.ones_like(v)
    trainer.update(0.9)
    trainer.reborn()
    assert len(person) == 1500 and person.splats["home"].abs().max() < 3
    assert person.splats["opacity"].sigmoid().min() > 0.01
    assert person.filmed[:300].mean() > person.filmed[300:].mean() + 0.05               # mostly where the film sees
    m = trainer.adam.state["home"][0]
    assert (m[:300] == 0).all() and (m[300:].abs().sum(1) > 0).any()


def test_the_optimiser_is_adam():
    torch.manual_seed(1)
    mine = torch.randn(5, 3, requires_grad=True)
    theirs = mine.detach().clone().requires_grad_(True)
    ours, other = tp.Adam(), torch.optim.Adam([theirs], lr=0.01, eps=1e-15)
    for i in range(20):
        for x in (mine, theirs):
            (((x - 1) ** 2).sum() * (1 + i % 3)).backward()
        ours.step("x", mine, 0.01)
        other.step()
        other.zero_grad()
    assert torch.allclose(mine, theirs, atol=1e-6)


def test_the_window_holds_the_person():
    chance, tops, lefts = random.Random(0), [], []
    for scale in (1, 2, 4):
        for _ in range(200):
            top, left, h, w = tp.window((100, 60, 900, 460), 704, 1280, scale, 10 ** 6, chance)
            assert top <= 100 and left <= 60 and top + h >= 900 and left + w >= 460
            top, left, h, w = tp.window((10, 5, 2500, 1300), 1408, 2560, scale, 500_000 // scale ** 2, chance)
            assert all(v % scale == 0 for v in (top, left, h, w)) and h * w <= 520_000 and top + h <= 2560 and left + w <= 1408
            tops.append(top)
            lefts.append(left)
    assert min(tops) <= 4 and max(tops) > 1700 and min(lefts) <= 4


def test_the_timetable():
    cams = [tp.Camera(K, np.eye(4), W, H, range(10), DEV), *(tp.Camera(K, np.eye(4), W, H, set(range(10)) - {3, i}, DEV) for i in range(4))]
    plan = tp.timetable(2000, cams, 10)
    assert all(f in cams[c].frames for f, looks in plan for c in looks) and all(1 <= len(looks) <= 2 for _, looks in plan)
    assert 0.45 < np.mean([0 in looks for _, looks in plan]) < 0.62
    assert all(looks == [0] for f, looks in plan if f == 3) and np.bincount([f for f, _ in plan]).min() == 200


def test_tidying_up(scene):
    person, _, _ = begin(scene, 4000)
    tp.tidy(person, scene["cams"], lambda c, f: scene["pics"][c], [0])
    n = len(person)
    assert n > 3600
    with torch.no_grad():
        s = person.splats
        s["opacity"][:20] = -6.0                                        # does nothing
        s["size"][20:30, 0] = np.log(0.3)                               # a needle
        s["home"][30:33] = T([0.9, 1.7, 0.6])                           # a speck far away
        at = T([0.45, 0.35, 0.0])
        s["home"][40:100] = at + 0.02 * torch.randn(60, 3)              # a cloud next to the legs, outside every outline
    removed = tp.tidy(person, scene["cams"], lambda c, f: scene["pics"][c], [0])
    assert removed["faint"] == 20 and removed["needles"] == 10 and removed["specks"] >= 3 and removed["outside"] >= 55
    assert n - 100 <= len(person) <= n - 90 + 5
    assert torch.cdist(person.place(0, False)[0], at[None]).min() > 0.08


def test_the_side_no_camera_saw_is_closed(scene):
    """With cameras in front only, whoever goes behind finds a back and not the inside of a mask."""
    half = [i for i, yaw in enumerate([5, *range(0, 360, 45)]) if min(yaw, 360 - yaw) <= 90]
    person, block, skin = begin(scene, which=half)
    x = person.place(0, False)[0]
    back = skin[(skin[:, 2] < skin[:, 2].min() + 0.03) & (skin[:, 1] > 1.0)]
    with torch.no_grad():
        person.keep((x[:, 2] > -0.05).nonzero()[:, 0])
    n = len(person)
    added = tp.close_gaps(person, block, skin, shots(scene, half), 0)
    assert added > 100 and len(person) == n + added and (person.filmed[n:] == -1).all()
    assert torch.cdist(back, person.place(0, False)[0]).amin(1).quantile(0.9) < 0.06
    # seen from behind it hides what is in front
    m, q, _ = person.place(0, False)
    _, cover, _ = gs_render.render(m, q, person.splats["size"].exp(), person.opacity(0), person.colours(0), T(K),
                                   T(people.filmed_from(180, 10, 2.4, 0.9)), H, W)
    solid = T(people.picture(scene["paint"], scene["surface"], scene["faces"], K, people.filmed_from(180, 10, 2.4, 0.9), H, W)[1]) > 200
    assert cover[solid].quantile(0.1) > 0.8


def test_in_the_frame_of_the_camera_and_in_order(scene):
    person, _, _ = begin(scene)
    w2c = scene["cams"][0].w2c
    with torch.no_grad():
        m, q, _ = person.place(0, True)
        a = gs_render.render(m, q, person.splats["size"].exp(), person.opacity(0), person.colours(0), T(K), w2c, H, W)
        step = person.splats["home"].diff(dim=0).norm(dim=1).mean()
    tp.in_order(person)
    s = tp.before_camera(person, 0, w2c)
    with torch.no_grad():
        b = gs_render.render(s["means"], s["quats"], s["scales"], s["opacity"], s["colors"], T(K), torch.eye(4, device=DEV), H, W)
    assert s["means"][:, 2].min() > 1 and all(torch.allclose(x, y, atol=2e-4) for x, y in zip(a, b))
    assert person.splats["home"].diff(dim=0).norm(dim=1).mean() < 0.35 * step


def test_a_moving_person_is_one_set_of_splats():
    """Five frames of an arm that opens: learned from four of them, the other one comes out right."""
    surface, faces = zip(*(people.skin(people.skeleton(arm=0.15 + 0.2 * i), rings=14, sides=14) for i in range(5)))
    surface, faces = np.array(surface), faces[0]
    paint = people.painted(surface[0], faces)
    cams, pics = [], {}
    for c, yaw in enumerate([5, *range(0, 360, 60)]):
        w2c = people.filmed_from(yaw, 10, distance=2.4, height=0.9)
        cams.append(tp.Camera(K, np.stack([w2c] * 5), W, H, [0, 1, 3, 4], DEV))
        for f in range(5):
            rgb, a, d = people.picture(paint, surface[f], faces, K, w2c, H, W)
            pics[c, f] = torch.tensor(rgb), torch.tensor(a), box(a > 127), torch.tensor(d)
    torch.manual_seed(0)
    data = bm.handles(surface, faces, count=150)
    motion, r = bm.Motion(data, DEV, torch), int(data["rest"])
    look = [c.shot(r, pics[i, r][0].to(DEV).float() / 255, pics[i, r][1].to(DEV).float() / 255) | {"depth": pics[i, r][3].to(DEV)} for i, c in enumerate(cams)]
    first, _ = tp.first_splats(T(surface[r]), look, 1500, 0.02, 0.8)
    nodes, weights, home, _ = motion.bind(first.pop("x"), T(surface[r]), r)
    person = tp.Person(dict(first, home=home, nodes=nodes, weights=weights), motion)
    tp.Trainer(person, cams, lambda c, f: pics[c, f][:3], 120, limit=20_000).run()

    def error(f):
        rgb, a, _, _ = pics[2, f]
        with torch.no_grad():
            m, q, _ = person.place(f, False)
            out, cover, _ = gs_render.render(m, q, person.splats["size"].exp(), person.opacity(f), person.colours(f), T(K), cams[2].at(f)[1], H, W)
        there = (a > 5) | (cover > 0.02)
        return float(-10 * torch.log10(((out - rgb.float() / 255 * (a.float() / 255)[..., None])[there] ** 2).mean()))

    got = [error(f) for f in range(5)]
    assert min(got) > 19 and got[2] > np.mean(got) - 1.5, got
