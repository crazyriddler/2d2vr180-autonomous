"""workers/matte.py: the outline network against the released weights, and what is done with the outline (CPU)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from imaginary_card import DEV
import matte


def subject(soft, h=1280, w=704):
    """A textured subject whose edge fades over `soft` pixels into another texture: picture, outline, its own colours."""
    y, x = np.mgrid[0:h, 0:w]
    inside = (1 - np.hypot((x - w / 2) / (w * 0.3), (y - h / 2) / (h * 0.35))) * 300
    alpha = np.clip(inside / soft + 0.5, 0, 1)
    front = np.stack([0.6 + 0.3 * np.sin(y / 25), 0.4 + 0.1 * np.cos(x / 9), 0.3 + 0.2 * np.sin(x / 40)], -1)
    back = np.stack([0.2 + 0.1 * np.sin(x / 7), 0.7 + 0 * x, 0.6 + 0.3 * np.cos(y / 13)], -1)
    rgb = alpha[..., None] * front + (1 - alpha[..., None]) * back
    return *(torch.from_numpy(a).permute(2, 0, 1)[None].float() for a in (rgb, alpha[..., None], front)),


def test_the_network_has_the_released_weights_shapes(checkpoints, same_weights):
    from triposplat_model import BiRefNet

    with torch.device("meta"):
        net = BiRefNet()
    same_weights(net.state_dict(), checkpoints["birefnet"]["tensors"])


@pytest.mark.parametrize("size", [1, 5, 6, 90])
def test_box_blur_is_a_mean_over_a_window(size):
    x = torch.rand(2, 3, 40, 50)
    got = matte.box_blur(x, size)
    pad = (size // 2, size - 1 - size // 2) * 2
    kernel = torch.ones(3, 1, size, size)
    total = F.conv2d(F.pad(x, pad), kernel, groups=3)
    count = F.conv2d(F.pad(torch.ones_like(x), pad), kernel, groups=3)
    assert torch.allclose(got, total / count, atol=2e-5)


@pytest.mark.parametrize("soft", [4, 12])
def test_soft_edges_keep_the_subject_colour_and_not_the_background(soft):
    rgb, alpha, own = subject(soft)
    front = matte.own_colours(rgb, alpha)
    edge = ((alpha > 0.1) & (alpha < 0.9)).expand_as(rgb)
    before, after = (rgb - own).abs()[edge].mean(), (front - own).abs()[edge].mean()
    assert before > 0.15 and after < before / 3.5
    solid = (alpha == 1).expand_as(rgb)
    assert torch.allclose(front[solid], rgb[solid], atol=2e-3)


class Finder:
    """Stands for the network: marks what is redder than it is blue; notes the size of what it is shown."""

    def __init__(self, fail_above=99):
        self.seen, self.fail_above = [], fail_above

    def __call__(self, x):
        if len(x) > self.fail_above:
            raise torch.cuda.OutOfMemoryError("no room")
        self.seen.append(tuple(x.shape))
        mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (matte.MEAN, matte.STD))
        rgb = x * std + mean
        return ((rgb[:, :1] - rgb[:, 2:]) * 4).clamp(0, 1)


def cutter(**kw):
    m = matte.Matte.__new__(matte.Matte)
    m.net, m.dtype, m.device, m.batch, m.said = Finder(**kw), torch.float32, torch.device(DEV), 2, []
    m.log = m.said.append
    return m


def picture(boxes, h=300, w=400):
    img = np.zeros((h, w, 3), np.uint8)
    img[...] = (30, 60, 200)
    for y0, y1, x0, x1 in boxes:
        img[y0:y1, x0:x1] = (220, 120, 40)
    return img


def test_pictures_come_out_in_order_with_their_outline_and_colours():
    m = cutter()
    pictures = [picture([(50, 200, 40 + 30 * k, 140 + 30 * k)]) for k in range(5)]
    out = list(m.run(iter(pictures)))
    assert [s[0] for s in m.net.seen] == [2, 2, 1] and all(s[2:] == (1024, 1024) for s in m.net.seen)
    for k, (alpha, colours) in enumerate(out):
        assert alpha.shape == (300, 400) and alpha.dtype == colours.dtype == np.uint8 and colours.shape == (300, 400, 3)
        assert matte.bounds(alpha > 127) == pytest.approx((50, 200, 40 + 30 * k, 140 + 30 * k), abs=1)
        assert np.abs(colours[120, 90 + 30 * k].astype(int) - (220, 120, 40)).max() <= 1


def test_fewer_pictures_at_a_time_when_memory_runs_out():
    m = cutter(fail_above=1)
    out = list(m.run(picture([(50, 200, 60, 160)]) for _ in range(3)))
    assert len(out) == 3 and m.batch == 1 and len(m.said) == 1
    m = cutter(fail_above=0)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        list(m.run([picture([(50, 200, 60, 160)])]))


def test_a_photo_is_looked_at_twice_and_only_the_person_named_is_kept():
    img = picture([(60, 200, 40, 120), (80, 220, 300, 380)])
    rgb = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
    m = cutter()
    rgb = rgb.to(DEV)
    both = m.closely(rgb)[0, 0].numpy() > 0.5
    assert both[130, 80] and both[130, 340]
    near = np.zeros((300, 400), bool)
    near[62:198, 45:118] = True
    one = m.closely(rgb, near)[0, 0].numpy()
    assert one[130, 80] > 0.99 and not one[:, 200:].any()
    assert matte.bounds(one > 0.5) == pytest.approx((60, 200, 40, 120), abs=1)
    # the closer look finds something else entirely: the first is kept
    near = np.zeros((300, 400), bool)
    near[230:290, 150:250] = True
    assert (m.closely(rgb, near)[0, 0].numpy() > 0.5).sum() == both.sum() and m.said


def test_an_empty_picture_has_an_empty_outline():
    rgb = torch.from_numpy(picture([])).permute(2, 0, 1)[None].float() / 255
    assert not (cutter().closely(rgb) > 0).any()
    assert matte.bounds(np.zeros((4, 4), bool)) is None
