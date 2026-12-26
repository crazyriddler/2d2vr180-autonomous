"""GPU-free acceptance checks against a built CLI executable.

Covers the Definition-of-done items that do not need a GPU: launch, clear
errors instead of crashes (corrupted input, no GPU, license gate), and the
VR player serving a splat and a splat video. GPU items (model download,
inference, video) are in docs/QUALITY_GATES.md and docs/status/gates.json.

    python scripts/acceptance.py --app dist/2D2VR/2d2vr-cli[.exe]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    a = ap.parse_args()
    app = str(Path(a.app).resolve())
    tmp = Path(tempfile.mkdtemp(prefix="2d2vr-acc-"))
    env = dict(os.environ, TWOD2VR_HOME=str(tmp / "home"))
    results = []

    def run(*args):
        r = subprocess.run([app, *args], capture_output=True, text=True, env=env, timeout=600)
        return r.returncode, r.stdout + r.stderr

    def check(name, ok, detail=""):
        results.append({"check": name, "pass": bool(ok), "detail": detail[-400:]})
        print(f"{'PASS' if ok else 'FAIL'}  {name}")

    def report_of(out):
        m = re.search(r"report: (.+run_report\.json)", out)
        return json.loads(Path(m.group(1).strip()).read_text()) if m else None

    rc, out = run("--version")
    check("launch --version", rc == 0 and "2D2VR" in out, out)
    rc, out = run("doctor", "--json")
    try:
        d = json.loads(out[out.index("{"):])
        check("doctor --json", "gpus" in d and "ffmpeg" in d, out)
        check("bundled ffmpeg found", bool(d.get("ffmpeg")), out)
    except ValueError:
        check("doctor --json", False, out)

    bad = tmp / "corrupt.jpg"
    bad.write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    rc, out = run("run", str(bad))
    rep = report_of(out)
    check("corrupted input -> clear error + report", rc == 1 and rep and rep["status"] == "failed"
          and rep["error"]["code"] == "bad_input", out)

    import numpy as np
    from PIL import Image

    img = np.zeros((120, 160, 3), np.uint8)
    img[..., 0] = np.arange(160)[None, :]
    photo = tmp / "photo.png"
    Image.fromarray(img).save(photo)
    rc, out = run("run", str(photo), "--license-profile", "commercial")
    rep = report_of(out)
    check("no usable backend -> explained failure", rc == 1 and rep and rep["error"]["code"] == "no_backend"
          and rep["selection"]["rejected"], out)

    rc, out = run("models", "download", "infinisplat")
    check("license must be accepted before download", rc == 4, out)

    from twod2vr.scene import Camera, GaussianScene, write_gaussian_ply

    # the picture as a wall of splats 2 m away
    h, w, f = 120, 160, 150.0
    ys, xs = np.mgrid[0:h, 0:w]
    means = (np.stack([(xs + .5 - w / 2) / f, (ys + .5 - h / 2) / f, np.ones((h, w))], -1) * 2).reshape(-1, 3).astype(np.float32)
    n = len(means)
    wall = GaussianScene(means, np.full((n, 3), 2 / f, np.float32), np.tile(np.float32([1, 0, 0, 0]), (n, 1)), np.ones(n, np.float32),
                         img.reshape(-1, 3).astype(np.float32) / 255, cameras=[Camera(w, h, f, f, w / 2, h / 2)])
    ply = write_gaussian_ply(wall, tmp / "scene.ply")
    rc, out = run("view-vr", str(ply), "--check")
    check("WebXR player serves page, script and a splat", rc == 0 and "VR player OK" in out, out)

    from twod2vr.splv import codec

    c = codec()
    quant = c.default_quant(60, 45)
    arr = c.quantize(wall.means, wall.scales, wall.quats, wall.colors, wall.opacity, quant)
    video = tmp / "scene.splv"
    c.write_file(video, {"fps": 2, "count": n, "quant": quant,
                         "camera": {"width": w, "height": h, "fx": f, "fy": f, "cx": w / 2, "cy": h / 2}},
                 [(c.encode_frame(arr, None), True), (c.encode_frame(arr, arr), False)])
    rc, out = run("view-vr", str(video), "--check")
    check("WebXR player serves a splat video", rc == 0 and "VR player OK" in out, out)

    (tmp / "acceptance.json").write_text(json.dumps(results, indent=2))
    failed = [r for r in results if not r["pass"]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed; details in {tmp / 'acceptance.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
