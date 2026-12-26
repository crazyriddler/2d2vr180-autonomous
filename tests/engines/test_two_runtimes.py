"""The workers of the second runtime ('render-cu124': Python 3.10, PyTorch 2.4, NumPy 1.26, no OpenCV, no SciPy) as the app
runs them: a process of that runtime's Python, with files that the first runtime wrote. TWOD2VR_RENDER_PYTHON says where it is."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import splat_io
import splv_codec
from PIL import Image

import test_fit_worker as fit
import test_train_worker as train

PYTHON = os.environ.get("TWOD2VR_RENDER_PYTHON")
pytestmark = [pytest.mark.ram_only, pytest.mark.skipif(not PYTHON, reason="TWOD2VR_RENDER_PYTHON is not set")]
WORKERS = Path(__file__).resolve().parents[2] / "workers"


def run(script, request, folder):
    path = folder / "request.json"
    path.write_text(json.dumps(dict(request, allow_cpu=True)))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run([PYTHON, str(WORKERS / script), str(path)], capture_output=True, text=True, env=env, cwd=folder, timeout=500)
    events = [json.loads(line[8:]) for line in done.stdout.splitlines() if line.startswith("@@2D2VR ")]
    assert done.returncode == 0, [e for e in events if e["event"] == "error"] or done.stderr[-3000:]
    return next(e for e in events if e["event"] == "result")


@pytest.mark.parametrize("frames", [1, 3])
def test_the_trainer(tmp_path, frames, checkpoints):
    from safetensors.torch import save_file

    truth = train.prepare(tmp_path, frames, [0, 90, 180, 270])
    save_file(train.filters(checkpoints), str(tmp_path / "vgg.safetensors"))
    r = run("train_worker.py", train.request(tmp_path, steps=40, vgg=str(tmp_path / "vgg.safetensors")), tmp_path)
    assert r["report"]["views_used"] == 4 and Path(r["outputs"]["around"]).stat().st_size > 1000
    if frames == 1:
        s = splat_io.load(r["outputs"]["splats"])
    else:
        data = (Path(r["outputs"]["frames_dir"]) / "000000.bin").read_bytes()
        s = splv_codec.dequantize(splv_codec.decode_frame(data, r["count"], None), r["quant"])
        s["opacity"] = np.asarray(s["opacity"]).reshape(-1)
    assert len(s["means"]) == r["count"] and train.against_the_film(s, *truth["front", 0]) > 16


def test_the_fit(tmp_path):
    img = fit.photo()
    Image.fromarray(img).save(tmp_path / "photo.png")
    splat_io.save(tmp_path / "in.npz", dict(fit.wall(img), provenance=np.zeros(60 * 45)), fit.CAMERA)
    r = run("fit_worker.py", {"splats": str(tmp_path / "in.npz"), "out": str(tmp_path / "out.npz"), "image": str(tmp_path / "photo.png"),
                              "steps": 60, "pixels": 4000}, tmp_path)
    assert r["stats"]["db_after"] > r["stats"]["db_before"] + 2
    assert len(splat_io.load(r["outputs"]["splats"])["means"]) == 60 * 45
