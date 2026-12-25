"""workers/front_geometry.py on made-up scenes whose depth is known (CPU)."""

import math

import numpy as np
import pytest
import torch

import front_geometry as fg

H, W, F_PX = 120, 160, 150.0


def scene(shift=0.0):
    """A round 'person' 2 m away in front of a slanted wall at 4 m: log depth, picture, mask."""
    y, x = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
    wall = 4.0 + 0.004 * (x - W / 2)
    r2 = ((x - 80 - shift) / 28) ** 2 + ((y - 64) / 42) ** 2
    person = r2 < 1
    z = torch.where(person, 2.0 - 0.18 * torch.sqrt((1 - r2).clamp(min=0)), wall)
    img = torch.stack([torch.where(person, 0.85 - 0.1 * r2.clamp(max=1), 0.15 + 0.1 * torch.sin(x / 9)),
                       torch.where(person, torch.full_like(x, 0.6), 0.45 + 0.1 * torch.cos(y / 7)),
                       torch.where(person, 0.3 + 0 * x, 0.65 + 0 * x)])
    return torch.log(z), img, person


def test_the_measured_shape_with_the_networks_detail():
    true, _, person = scene()
    y, x = torch.meshgrid(torch.arange(H) * 1.0, torch.arange(W) * 1.0, indexing="ij")
    detail = 0.004 * torch.sin(x * 2.2) * torch.sin(y * 2.0)               # fine relief only the network sees
    drift = 0.10 * torch.sin(x / 50) + torch.where(person, 0.08, -0.05)      # its shape is off, by surface
    fine, ref = true + detail + drift - 0.3, true.clone()
    ref[:6] = fg.NAN
    a = fg.Anchor(fine, ref, cell=8)
    out = a.map(fine)
    inner = ~fg.dilate(fg.steps(true, 0.1), 5)
    err0 = fine - true - detail
    err0, err = (err0 - err0.median())[inner].abs(), (out - true - detail)[inner].abs()
    assert a.used and err.median() < 0.15 * err0.median() and err.quantile(0.95) < 0.02 < err0.median()
    # right next to the edge each side keeps its own correction
    edge = fg.dilate(fg.steps(true, 0.1), 2)
    assert (out - true - detail)[edge].abs().median() < 0.02
    # the same at twice the resolution
    big = torch.nn.functional.interpolate(fine[None, None], scale_factor=2, mode="nearest")[0, 0]
    out2 = a.map(big)
    assert (out2[::2, ::2] - out)[inner].abs().median() < 0.003


def test_people_keep_the_small_shapes_of_their_own_model():
    true, _, person = scene()
    y, x = torch.meshgrid(torch.arange(H) * 1.0, torch.arange(W) * 1.0, indexing="ij")
    nose = 0.03 * torch.exp(-((x - 80) ** 2 + (y - 50) ** 2) / (2 * 5.0 ** 2))
    fine, ref = true.clone(), true - nose
    ppl = person.float()
    without = fg.Anchor(fine, ref, cell=24).map(fine)
    with_ = fg.Anchor(fine, ref, people=ppl, cell=24, people_cell=3).map(fine)
    centre = (slice(46, 55), slice(76, 85))
    assert (without - ref)[centre].abs().mean() > 0.008
    assert (with_ - ref)[centre].abs().mean() < 0.005


def test_too_little_measured_depth_changes_nothing():
    true, _, _ = scene()
    ref = torch.full_like(true, fg.NAN)
    ref[0, :50] = 1.0
    a = fg.Anchor(true, ref)
    assert not a.used and torch.equal(a.map(true), true)


def test_edges_take_one_side_or_the_other():
    true, img, person = scene()
    soft = torch.nn.functional.avg_pool2d(true[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
    between = lambda d: ((d > math.log(2.1)) & (d < math.log(3.4))).sum()          # noqa: E731
    out, share = fg.sharpen_edges(soft, img)
    assert between(soft) > 200 and between(out) == 0 and 0 < share < 0.2
    assert ((out - true).abs() < 0.1).float().mean() > 0.995                         # on the right side
    far_away = ~fg.dilate(fg.steps(true, 0.1), 6)
    assert torch.equal(out[far_away], soft[far_away])
    flat = torch.full((40, 50), 1.0)
    assert fg.sharpen_edges(flat, torch.rand(3, 40, 50))[1] == 0.0


def test_the_background_goes_on_behind_the_person_as_far_as_the_parallax():
    true, img, person = scene()
    ld, rgb, a = fg.hidden_band(true, img, F_PX, move=0.2)
    got = a > 0
    assert (got & ~person).sum() == 0 and got.sum() > 300
    z = torch.exp(ld[got])
    assert (z > 3.5).all() and (z < 4.5).all()                                      # the wall's depth, no mixture
    # width: f * move * (1/2 - 1/4) = 7.5 px at the silhouette's left
    row = got[64]
    assert 6 <= int(row[:80].sum()) <= 9 and bool(row[52])
    # the colour of the wall, not of the person, and it fades at the far end
    assert rgb[2][got].min() > 0.55 and rgb[0][got].max() < 0.4
    left = a[64, :80][row[:80]]
    assert left[0] == 1.0 and left[-1] < 0.6
    # nothing without edges, nothing without movement
    assert fg.hidden_band(torch.full((30, 40), 1.0), torch.rand(3, 30, 40), F_PX)[2].sum() == 0
    assert fg.hidden_band(true, img, F_PX, move=0.0)[2].sum() == 0


def test_an_arm_in_front_of_a_body_in_front_of_a_wall():
    d = torch.full((60, 90), math.log(4.0))
    d[:, 30:90] = math.log(2.0)                 # body, reaching the right border
    d[20:40, 10:60] = math.log(1.4)             # arm across the wall and the body
    img = torch.zeros(3, 60, 90)
    img[0][d == math.log(4.0)], img[1][d == math.log(2.0)], img[2][d == math.log(1.4)] = 1, 1, 1
    ld, rgb, a = fg.hidden_band(d, img, 100.0, move=0.3)
    assert abs(float(torch.exp(ld[21, 20])) - 4.0) < 0.05 and rgb[0, 21, 20] > 0.9       # the wall behind the arm
    assert abs(float(torch.exp(ld[21, 45])) - 2.0) < 0.05 and rgb[1, 21, 45] > 0.9       # the body behind the arm
    z = torch.exp(ld[a > 0])
    assert ((z - 4).abs() < 0.05).logical_or((z - 2).abs() < 0.05).all()                 # never in between


def test_discs_cover_the_band_and_stay_the_same_number_in_videos():
    true, img, _ = scene()
    ld, rgb, a = fg.hidden_band(true, img, F_PX)
    p = fg.patches(ld, rgb, a, F_PX, F_PX, 1)
    assert len(p["means"]) == int((a > 0).sum()) and p["means"].shape[1] == 3
    u = p["means"][:, 0] / p["means"][:, 2] * F_PX + W / 2 - 0.5
    v = p["means"][:, 1] / p["means"][:, 2] * F_PX + H / 2 - 0.5
    assert torch.allclose(u, u.round(), atol=1e-3) and (a[v.round().long(), u.round().long()] > 0).all()
    q = fg.patches(ld, rgb, a, F_PX, F_PX, 3, everywhere=True)
    assert len(q["means"]) == math.ceil((H - 1) / 3) * math.ceil((W - 1) / 3) and torch.isfinite(q["means"]).all()
    none = fg.patches(torch.full_like(ld, fg.NAN), rgb, a * 0, F_PX, F_PX, 3, everywhere=True)
    assert len(none["means"]) == len(q["means"]) and none["opacity"].sum() == 0


def test_the_sky_goes_behind_everything():
    true, _, _ = scene()
    ref = true.clone()
    ref[:20] = fg.NAN                                   # a large unknown region: the sky, whatever the network says
    ref[70, 80] = fg.NAN                                # a speck on the person
    ref[119, 100:110] = fg.NAN                          # a small one the network sees far away
    fine = true.clone()
    fine[119] = math.log(300.0)
    out, back = fg.fill_far(ref, fine)
    assert torch.isfinite(out).all() and back[:20].all() and back[119, 100:110].all() and int(back.sum()) == 3210
    assert (out[:20] > true.max() + 0.5).all() and out[70, 80] == true[70, 80]
    assert (fg.fill_far(ref, fine, sky=4.0)[0][:20] == 4.0).all()                    # a video keeps one backdrop
    with pytest.raises(ValueError):
        fg.fill_far(torch.full_like(true, fg.NAN), fine)


def _video(n=12, noise=0.03, move=0.6, seed=0):
    """A person moving in front of a still wall; per-frame scale jumps and swelling regions in the depth."""
    g = torch.Generator().manual_seed(seed)
    y, x = torch.meshgrid(torch.arange(H) * 1.0, torch.arange(W) * 1.0, indexing="ij")
    tex = torch.nn.functional.interpolate(torch.rand(1, 3, 30, 40, generator=g), (H, W), mode="bicubic")[0] * 0.25
    for i in range(n):
        true, img, person = scene(shift=move * i)
        a, b = torch.randn(2, generator=g) * noise
        meas = true + a + b * torch.sin(x / 40 + i) + 0.006 * torch.randn(H, W, generator=g)
        pic = ((img * 0.75 + torch.where(person, torch.zeros(1), tex)).clamp(0, 1) * 255).byte()
        yield true, meas, pic.permute(1, 2, 0).numpy(), person


def test_depth_does_not_breathe_in_a_video():
    st = fg.Stabiliser()
    raw, out, info = [], [], None
    for true, meas, img, person in _video():
        d, info = st(meas, img)
        raw.append(meas - true)
        out.append(d - true)
    wall = (slice(5, 100), slice(2, 40))                                        # never covered by the person
    flicker = lambda s: torch.stack([a[wall] for a in s]).diff(dim=0).abs().mean()      # noqa: E731
    assert flicker(out) < 0.25 * flicker(raw)
    assert info["followed"] > 0.6
    assert torch.stack(out)[-1].abs().median() < 0.06                           # and it does not wander off


def test_a_real_change_of_depth_and_a_cut_are_followed_at_once():
    st = fg.Stabiliser()
    true, img, person = scene()
    pic = (img.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
    st(true, pic)
    nearer = torch.where(person, true - 0.2, true)                              # the person jumps forward
    d, _ = st(nearer, pic)
    inner = ~fg.dilate(fg.steps(true, 0.1), 4)
    assert (d - nearer)[inner].abs().max() < 0.03
    other = np.random.default_rng(0).integers(0, 255, pic.shape, np.uint8)      # another shot
    d, info = st(torch.full_like(true, 0.5), other)
    assert torch.allclose(d, torch.full_like(true, 0.5)) and info["scale"] == 1.0


def test_still_points_settle_and_changing_ones_do_not_wait():
    hold = fg.Hold()
    rgb = torch.full((100, 3), 0.5)
    g = torch.Generator().manual_seed(0)
    seen = []
    for i in range(20):
        v = torch.zeros(100, 4) + 0.1 * torch.randn(100, 4, generator=g)
        c = rgb.clone()
        if i >= 10:
            c[:50] = 0.5 + 0.1 * ((i % 2) * 2 - 1)                             # these change colour every frame
            v[:50] += i
        p = hold.pace(c, still=2, moving=10)
        out = hold("raw", v, p)
        hold("rgb", c, p)
        seen.append(out)
        if i >= 10:
            assert torch.allclose(out[:50], v[:50])
    s = torch.stack(seen)[5:, 50:]
    assert s.diff(dim=0).abs().mean() < 0.35 * 0.1 * 1.13 * 1.0


def test_resizing_a_depth_map_keeps_its_edges():
    true, _, _ = scene()
    d = true.clone()
    d[:4] = fg.NAN
    out = fg.resize_log(d, (H * 2, W * 2))
    z = torch.exp(out[torch.isfinite(out)])
    assert not ((z > 2.1) & (z < 3.5)).any() and torch.isnan(out[:7]).all() and torch.isfinite(out[8:]).all()
