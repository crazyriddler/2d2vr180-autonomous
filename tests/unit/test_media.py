import numpy as np
import pytest

from twod2vr.media import MediaError, classify_path, find_cuts, load_image, one_shot, parse_ffmpeg_probe, probe_video, still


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


def test_cuts_are_found(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(0)
    a, b = (np.kron(rng.integers(0, 255, (30, 40)), np.ones((8, 8))).astype(np.uint8) for _ in range(2))

    def write(name, pictures):
        out = []
        for i, x in enumerate(pictures):
            out.append(tmp_path / f"{name}{i:03d}.jpg")
            Image.fromarray(x).save(out[-1], quality=92)
        return out
    pan, other = ([np.roll(x, 2 * i, 1) for i in range(20)] for x in (a, b))
    assert find_cuts(write("pan", pan)) == []                           # the camera moves: one shot
    assert find_cuts(write("cut", pan + other)) == [20]
    assert find_cuts(write("three", pan + other + pan[::-1])) == [20, 40]
    assert find_cuts(write("flash", pan[:10] + [np.full_like(a, 250)] + pan[11:])) == []
    assert find_cuts(write("one", pan[:1])) == [] == find_cuts(write("two", pan[:2]))


def test_only_one_shot_is_used():
    assert one_shot(60, []) == (0, 60)
    assert one_shot(60, [20, 40]) == (0, 20)
    assert one_shot(60, [4, 40]) == (4, 40)                             # it starts right before a cut
    assert one_shot(60, [4, 8]) == (8, 60)


def test_corrupted_video(tmp_path):
    p = tmp_path / "bad.mp4"
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100)
    with pytest.raises(MediaError):
        probe_video(p)
