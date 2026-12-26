"""workers/infinisplat_net.py: fits the released checkpoint; its algebra and sampling behave."""

import numpy as np
import pytest
import torch

from imaginary_card import DEV
import infinisplat_net as net


def test_the_network_is_the_released_checkpoint(checkpoints, same_weights):
    pytest.importorskip("dinov3")
    model = net.empty()
    ck = {f"{part}.{k[len(p):]}": v for k, v in checkpoints["infinisplat_lidar"]["tensors"].items()
          for part, p in net.PARTS.items() if k.startswith(p)}
    assert len(ck) == len(checkpoints["infinisplat_lidar"]["tensors"]) == 921
    same_weights(model.state_dict(), ck)


def _random_cov(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 4, generator=g)
    s = torch.exp(torch.rand(n, 3, generator=g) * 6 - 8)          # sizes from 0.3 mm to 13 cm
    a = net.quat_to_matrix(q) * s[:, None]
    return a @ a.transpose(-1, -2), s


def test_covariance_to_size_and_rotation_and_back():
    cov, s = _random_cov(4000)
    scale, quat = net.cov_to_scale_quat(cov)
    assert torch.allclose(scale, s.sort(-1, descending=True).values, rtol=3e-2)    # float32 covariances
    a = net.quat_to_matrix(quat) * scale[:, None]
    size = cov.diagonal(dim1=-2, dim2=-1).sum(-1)
    assert ((a @ a.transpose(-1, -2) - cov).abs().amax((1, 2)) / size).max() < 1e-3
    assert (quat[:, 0] >= 0).all() and torch.allclose(quat.norm(dim=-1), torch.ones(4000), atol=1e-5)
    # degenerate: equal sizes, already diagonal, flat
    c = torch.stack([torch.eye(3) * 4e-4, torch.diag(torch.tensor([1e-6, 4e-4, 1e-10])), torch.zeros(3, 3)])
    scale, quat = net.cov_to_scale_quat(c)
    assert torch.isfinite(scale).all() and torch.isfinite(quat).all() and (scale > 0).all()
    assert torch.allclose(scale[1], torch.tensor([2e-2, 1e-3, 1e-5]), rtol=1e-3)


def test_quaternions_match_scipy():
    Rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    q = torch.randn(500, 4, generator=torch.Generator().manual_seed(3))
    m = net.quat_to_matrix(q)
    ref = Rotation.from_quat(q[:, [1, 2, 3, 0]].numpy()).as_matrix()
    assert np.allclose(m.numpy(), ref, atol=1e-5)
    back = net.matrix_to_quat(m)
    want = torch.nn.functional.normalize(q, dim=-1)
    want = torch.where(want[:, :1] < 0, -want, want)
    assert torch.allclose(back, want, atol=1e-4)


def test_neutral_network_output_gives_pixel_sized_splats_on_the_surface():
    h, w, f = 60, 80, 70.0
    yx = net.pixel_grid(h, w, DEV)
    depth = torch.full((h * w,), 2.0, device=DEV)
    rgb = torch.rand(h * w, 3, device=DEV)
    raw = torch.zeros(h * w, 14, device=DEV)
    m, cov, col, op = net.compose(raw, yx, depth, rgb, f, f, (h, w))
    assert torch.allclose(m[:, 2], torch.full((h * w,), 2.0), rtol=2e-3)
    assert torch.allclose(m[:, 2], net.placed(depth, 2.0), rtol=1e-5)
    # the centre of pixel (row 0, column 0), principal point at the picture's centre
    assert torch.allclose(m[0, :2], torch.tensor([(0.5 - w / 2) / f * 2, (0.5 - h / 2) / f * 2]), rtol=5e-3)
    across = torch.sqrt(cov[:, 0, 0] * cov[:, 1, 1]).sqrt()
    assert torch.allclose(across, torch.full_like(across, 2.0 / f), rtol=2e-2)   # one pixel at 2 m
    assert torch.allclose(op, torch.full((h * w,), 0.5)) and torch.allclose(col, rgb.clamp(0.01, 0.99), atol=1e-4)


def test_close_ups_and_distant_scenes_scale_exactly():
    """The same picture ten times closer gives the same splats ten times smaller (nothing is tied to metres)."""
    yx = net.pixel_grid(20, 30, DEV)
    depth = 1 + torch.rand(600, generator=torch.Generator().manual_seed(0)).to(DEV)
    raw = torch.randn(600, 14, generator=torch.Generator().manual_seed(1)).to(DEV)
    rgb = torch.rand(600, 3, device=DEV)
    m1, c1, _, _ = net.compose(raw, yx, depth, rgb, 25.0, 25.0, (20, 30))
    m2, c2, _, _ = net.compose(raw, yx, depth * 0.1, rgb, 25.0, 25.0, (20, 30))
    assert torch.allclose(m2, m1 * 0.1, rtol=1e-4) and torch.allclose(c2, c1 * 0.01, rtol=1e-3, atol=1e-9)


def test_samples_leave_depth_edges_free_and_follow_the_area():
    h, w = 80, 100
    depth = torch.full((h, w), 4.0)
    depth[20:60, 30:70] = 2.0                                       # a box in front of a wall
    img = torch.rand(3, h, w)
    budget = 12000                                                  # more than there are pixels
    yx, area, kind, d = net.surface_samples(depth, img, 90.0, 90.0, w / 2, h / 2, budget)
    assert len(yx) == len(area) == len(kind) == len(d) == budget and (area > 0).all()
    assert ((d == 4.0) | (d == 2.0)).all()                          # the depth of its own surface, no mixture
    col, row = (yx[:, 1] + 1) / 2 * w - 0.5, (yx[:, 0] + 1) / 2 * h - 0.5
    inside = (row > 20) & (row < 59) & (col > 30) & (col < 69)
    outside = (row < 19) | (row > 60) | (col < 29) | (col > 70)
    faces = kind == net.FACE
    on_edge = faces & ~inside & ~outside & ~((row - row.round()).abs() < 1e-3) & ~((col - col.round()).abs() < 1e-3)
    assert on_edge.sum() == 0                                       # nothing inside a triangle across the edge
    # deterministic
    yx2, _, _, _ = net.surface_samples(depth, img, 90.0, 90.0, w / 2, h / 2, budget)
    assert torch.equal(yx, yx2)


def test_prompts_are_repeatable_and_can_prefer_people():
    depth = torch.rand(50, 60) + 1
    valid = torch.ones(50, 60, dtype=torch.bool)
    valid[:10] = False
    xy, d = net.prompts(depth, valid, n=200, seed=5)
    xy2, _ = net.prompts(depth, valid, n=200, seed=5)
    assert xy.shape == (200, 2) and torch.equal(xy, xy2) and (xy[:, 1] >= 10 / 50).all()
    row, col = (xy[:, 1] * 50 - 0.5).round().long(), (xy[:, 0] * 60 - 0.5).round().long()
    assert torch.equal(depth[row, col], d)
    weight = torch.ones(50, 60)
    weight[20:40, 20:40] = 20
    xy, _ = net.prompts(depth, valid, n=200, seed=5, weight=weight)
    inside = ((xy[:, 1] > 0.4) & (xy[:, 1] < 0.8) & (xy[:, 0] > 1 / 3) & (xy[:, 0] < 2 / 3)).float().mean()
    assert inside > 0.6
    with pytest.raises(ValueError):
        net.prompts(depth, torch.zeros_like(valid))
