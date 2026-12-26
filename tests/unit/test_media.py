import numpy as np
import pytest

from twod2vr.media import MediaError, classify_path, load_image, one_shot, parse_ffmpeg_probe, probe_video, still


def test_classify(tmp_path):
    assert classify_path(tmp_path / "a.JPG") == "photo"
    assert classify_path(tmp_path / "a.webp") == "photo"
    assert classify_path(tmp_path / "a.mov") == "video"
    with pytest.raises(MediaError):
        classify_path(tmp_path / "a.txt")


def test_corrupted_image(tmp_path):
    p = tmp_path / "bad.jpg"
    p.write_bytes(b"\xff\xd8\xff garbage")
    with pytest.raises(MediaError):
        load_image(p)


def test_parse_probe_rotation():
    txt = ("Duration: 00:00:12.50, start: 0.000000, bitrate: 9000 kb/s\n"
           "  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709), 1920x1080, "
           "8000 kb/s, 29.97 fps, 29.97 tbr, 90k tbn (default)\n"
           "    Side data:\n      displaymatrix: rotation of -90.00 degrees\n")
    info = parse_ffmpeg_probe(txt)
    assert (info.width, info.height) == (1080, 1920)
    assert info.fps == pytest.approx(29.97) and info.duration_s == pytest.approx(12.5)


def test_a_still_of_a_video(videos, tmp_path):
    import io

    from PIL import Image

    red = []
    for at in (0.0, 2.5):
        im = np.asarray(Image.open(io.BytesIO(still(videos["dynamic"], at)))).astype(int)
        assert im.shape == (240, 160, 3)
        red.append(np.flatnonzero(((im[60] - [255, 0, 0]) ** 2).sum(-1) < 3000).mean())
    assert red[1] > red[0] + 60                                          # the square moves 2 pixels a frame, 15 a second
    assert max(Image.open(io.BytesIO(still(videos["dynamic"], 0, max_side=80))).size) == 80
    (tmp_path / "bad.mp4").write_bytes(b"nothing")
    assert still(tmp_path / "bad.mp4") is None


def test_only_one_shot_is_used(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(0)
    a, b = (np.kron(rng.integers(0, 255, (30, 40)), np.ones((8, 8))).astype(np.uint8) for _ in range(2))

    def write(name, pictures):
        out = []
        for i, x in enumerate(pictures):
            out.append(tmp_path / f"{name}{i:03d}.jpg")
            Image.fromarray(x).save(out[-1], quality=92)
        return out
    moving = [np.roll(a, 2 * i, 1) for i in range(20)]                  # the camera pans: one shot
    assert one_shot(write("pan", moving)) == (0, 20)
    assert one_shot(write("cut", moving + [np.roll(b, 2 * i, 1) for i in range(10)])) == (0, 20)
    assert one_shot(write("late", moving[:4] + [np.roll(b, 2 * i, 1) for i in range(30)])) == (4, 34)        # it starts right before a cut
    flash = moving[:10] + [np.full_like(a, 250)] + moving[11:]
    assert one_shot(write("flash", flash)) == (0, 20)
    assert one_shot(write("two", moving[:2])) == (0, 2)


def test_corrupted_video(tmp_path):
    p = tmp_path / "bad.mp4"
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100)
    with pytest.raises(MediaError):
        probe_video(p)
