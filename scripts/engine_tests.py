"""The engines' tests (tests/engines) with the exact package versions that the app installs, on the CPU. No model weights: the
networks have random numbers, or a stand-in answers for them.

    python scripts/engine_tests.py --make build/engine-tests        makes both environments (Linux; PyTorch's CPU builds)
    python scripts/engine_tests.py --home D:/2d2vr-home             uses the runtimes that the app installed there (Windows)
    python scripts/engine_tests.py --make build/engine-tests --card through the branches of a graphics card, with an imaginary one

Options that are not known here go on to pytest. It needs 'uv' (the app's own in build/bin, or the one on the PATH).
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
os.environ["PATH"] = str(REPO / "build" / "bin") + os.pathsep + os.environ.get("PATH", "")          # the bundled uv, if it is there

from twod2vr.runtimes import RuntimeManager, find_uv, load_runtime_manifest  # noqa: E402

PHOTO, RENDER = "photo-cu128", "render-cu124"
TOOLS = ["pytest==9.1.1", "pytest-xdist"]
LINUX = {"triton-windows": "triton==3.4.0", "gsplat": None, "ninja": None}      # gsplat is only built for CUDA; the workers then
#                                                                                 use their own renderer (gs_render.ENGINE)
CARD = {"torch": "torch==2.10.0", "torchvision": "torchvision==0.25.0"}         # what the imaginary card is made for


def make(folder: Path, uv: str, torch_index: str, card: bool = False) -> tuple[Path, Path, list[str]]:
    """Both environments with the versions of the Windows locks → their interpreters and the upstream code's folders.
    card: only the first, with the PyTorch of the imaginary card."""
    specs, pythons = load_runtime_manifest(), {}
    folder.mkdir(parents=True, exist_ok=True)
    for rid in (PHOTO, RENDER):
        env, torch, rest = folder / (rid + "-card" * card), [], []
        pythons[rid] = env / "bin" / "python"
        if card and rid == RENDER:
            continue
        for line in (REPO / "config" / specs[rid].lock).read_text(encoding="utf-8").splitlines():
            name = line.split("==")[0].strip()
            if name and not name.startswith("#"):
                pinned = CARD.get(name) if card else None
                (torch if name in ("torch", "torchvision") else rest).append(pinned or LINUX.get(name, line.strip()))
        subprocess.run([uv, "venv", "-q", "--allow-existing", "--python", specs[rid].python, str(env)], check=True)
        install = [uv, "pip", "install", "-q", "--python", str(pythons[rid])]
        subprocess.run([*install, "--index-url", torch_index, "--extra-index-url", "https://pypi.org/simple", *torch], check=True)
        subprocess.run([*install, "--no-deps", *(r for r in rest if r)], check=True)
    paths = []
    for a in specs[PHOTO].archives_no_deps:
        if a.get("copy_package") in ("dinov3", "fdanyone", "sam_3d_body"):
            where = folder / a["name"]
            if not where.exists():
                print("downloading", a["url"], flush=True)
                with urllib.request.urlopen(a["url"], timeout=300) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
                    z.extractall(where)
            paths += [str(p) for p in where.iterdir()]
    return pythons[PHOTO], pythons[RENDER], paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--make", type=Path, metavar="FOLDER")
    where.add_argument("--home", type=Path, metavar="FOLDER")
    ap.add_argument("--card", action="store_true", help="with --make: on a graphics card that is not there")
    ap.add_argument("--torch-index", default="https://download.pytorch.org/whl/cpu", help="with --make: where PyTorch comes from")
    ap.add_argument("-n", "--processes", default=str(min(4, os.cpu_count() or 1)))
    a, rest = ap.parse_known_args()
    if a.card and not a.make:
        ap.error("--card needs --make")
    uv = find_uv()
    if not uv:
        sys.exit("'uv' was not found")
    if a.make:
        photo, render, paths = make(a.make.resolve(), uv, a.torch_index, a.card)
    else:
        rm = RuntimeManager(root=a.home.resolve() / "runtimes")
        photo, render, paths = rm.python(PHOTO), rm.python(RENDER), []
    subprocess.run([uv, "pip", "install", "-q", "--python", str(photo), *TOOLS], check=True)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env |= {"PYTHONPATH": os.pathsep.join(paths), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8",
            "TWOD2VR_ALL_ENGINE_TESTS": "1"}
    if render.exists():
        env["TWOD2VR_RENDER_PYTHON"] = str(render)
    if a.card:
        env["TWOD2VR_IMAGINARY_CARD"] = "1"
    # one thread each: more only get in each other's way
    return subprocess.run([str(photo), "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", a.processes, "--dist", "worksteal",
                           "--durations=10", "-rs", "tests/engines", *rest], cwd=REPO, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
