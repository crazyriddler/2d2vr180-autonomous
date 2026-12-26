"""What the packaged app installs, on a clean Windows machine of GitHub's (with internet, without a graphics card).

With the *packaged* command line, as a user's computer would:
  1. install both runtimes with the bundled uv, each with its import smoke test;
  2. run the engines' tests (tests/engines) inside them: the workers' own code with random or stand-in networks, on the CPU;
  3. download the smallest model through the model manager (its licence accepted explicitly) and check its SHA256.
No model runs here: that needs the graphics card, and is tried on the RTX 4080.

    python scripts/ci_integration.py --app dist/2D2VR/2d2vr-cli.exe --out ci-out
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNTIMES = ("photo-cu128", "render-cu124")
MODEL = "birefnet"


def sh(cmd, env, log) -> int:
    print("$ " + " ".join(map(str, cmd)), flush=True)
    t = time.time()
    with open(log, "a", encoding="utf-8") as lf:
        p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            lf.write(line)
            print("   " + line.rstrip()[:300], flush=True)
        rc = p.wait()
    print(f"-> exit {rc} in {time.time() - t:.0f}s", flush=True)
    return rc


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    ap.add_argument("--out", default="ci-out")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    home = Path(env.setdefault("TWOD2VR_HOME", str(out / "home")))
    log, results = out / "integration.log", {}
    for rid in RUNTIMES:
        results[f"install_{rid}"] = sh([a.app, "runtimes", "install", rid], env, log) == 0
        state = home / "runtimes" / rid / "installed.json"
        if state.exists():
            results[f"smoke_{rid}"] = json.loads(state.read_text()).get("smoke_test")
    if all(results[f"install_{rid}"] for rid in RUNTIMES):
        results["engine_tests"] = sh([sys.executable, REPO / "scripts" / "engine_tests.py", "--home", home], env, log) == 0
    results["model_download"] = sh([a.app, "models", "download", MODEL, "--accept-license"], env, log) == 0
    results["model_verify"] = sh([a.app, "models", "verify", MODEL], env, log) == 0
    sh([a.app, "models", "list"], env, log)
    sh([a.app, "backends"], env, log)
    (out / "summary.json").write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps(results, indent=2, default=str))
    good = [v["ok"] if isinstance(v, dict) else v for v in results.values()]
    return 0 if all(good) and "engine_tests" in results else 1


if __name__ == "__main__":
    sys.exit(main())
