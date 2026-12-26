from pathlib import Path

import pytest
from helpers import FakeRuntimes, install_fake_model, synthetic_image, textured_world, write_video

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def app_home(tmp_path, monkeypatch):
    home = tmp_path / "apphome"
    monkeypatch.setenv("TWOD2VR_HOME", str(home))
    return home


@pytest.fixture
def rtx4080():
    from twod2vr.hardware import GpuInfo, HardwareReport

    return HardwareReport(os="Windows", os_version="10.0.26100", python="3.11", cpu="test", cpu_count=16,
                          ram_total_mib=65536, disk_free_mib=500_000, disk_path="C:/", ffmpeg="ffmpeg",
                          gpus=[GpuInfo(0, "NVIDIA GeForce RTX 4080", 16376, 15000, "576.02", "8.9", "12.9")])


@pytest.fixture
def no_gpu(rtx4080):
    rtx4080.gpus = []
    return rtx4080


FAKES = REPO / "tests" / "fakes"
MODELS = {"front": ("infinisplat", "moge-3-vitl"),
          "person": ("4danyone", "sam-3d-body", "birefnet", "sapiens2-seg-0.4b", "moge-3-vitl"),
          "object": ("triposplat", "birefnet", "moge-3-vitl")}


@pytest.fixture
def ctx(app_home, tmp_path, monkeypatch):
    """The three engines ready to work: stand-ins for their workers (tests/fakes/engines.py; joining is done by the real one)
    and the models that each cannot do without."""
    from twod2vr.backends import engine
    from twod2vr.backends.base import BackendContext
    from twod2vr.models import ModelManager

    folder = tmp_path / "fake workers"
    folder.mkdir()
    for stage, script in engine.SCRIPTS.items():
        if stage != "join":
            start = folder / stage / script
            start.parent.mkdir()
            start.write_text(f"import sys\nsys.path.insert(0, {str(FAKES)!r})\nimport engines\nengines.start({stage!r})\n")
            monkeypatch.setitem(engine.SCRIPTS, stage, str(start))
    mm = ModelManager()
    for mid in {m for ids in MODELS.values() for m in ids}:
        install_fake_model(mm, mid)
    return BackendContext(mm, FakeRuntimes(), "personal_research")


@pytest.fixture
def photo(tmp_path):
    from PIL import Image

    p = tmp_path / "photo.jpg"
    Image.fromarray(synthetic_image()).save(p, quality=95)
    return p


@pytest.fixture
def videos(tmp_path):
    world = textured_world()
    n = 45
    static = [world[:, 100:260].copy() for _ in range(n)]
    dynamic = []
    for i in range(n):
        f = world[:, 100:260].copy()
        x = 10 + i * 2
        f[40:80, x:x + 30] = [255, 0, 0]
        dynamic.append(f)
    pan = [world[:, 40 + i * 2: 200 + i * 2].copy() for i in range(n)]
    out = {}
    for name, frames in (("static", static), ("dynamic", dynamic), ("pan", pan)):
        out[name] = write_video(tmp_path / f"{name}.mp4", frames)
    return out
