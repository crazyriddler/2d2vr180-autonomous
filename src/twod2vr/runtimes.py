"""Isolated ML runtimes (one per compatible dependency family).

The GUI process never imports torch. Each backend family gets its own
Python environment under ``<app-data>/runtimes/<id>``, created by a bundled
``uv`` binary from pinned wheels. Workers run as subprocesses of that
runtime's interpreter and talk JSON lines over stdout (see workers/_protocol.py).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .paths import app_paths, bundled_bin_dir, config_dir, workers_dir

_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


UPDATE_GB = 0.1             # what is downloaded to update an engine whose PyTorch does not change


class RuntimeInstallError(Exception):
    pass


@dataclass
class RuntimeSpec:
    id: str
    description: str
    python: str
    torch_index: str
    lock: str                               # path relative to config/, exact Windows lock
    local_versions: dict = field(default_factory=dict)   # e.g. {"torch": "+cu128"}
    archives_no_deps: list[dict] = field(default_factory=list)
    extra_index: str | None = None
    min_driver: str | None = None
    approx_size_gb: float | None = None
    status: str = "unverified"
    smoke_test: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "RuntimeSpec":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


def load_runtime_manifest(path: Path | None = None) -> dict[str, RuntimeSpec]:
    data = json.loads((path or config_dir() / "runtime-manifest.json").read_text(encoding="utf-8"))
    return {r["id"]: RuntimeSpec.from_dict(r) for r in data["runtimes"]}


def find_uv() -> str | None:
    exe = "uv.exe" if sys.platform == "win32" else "uv"
    cand = bundled_bin_dir() / exe
    if cand.exists():
        return str(cand)
    return shutil.which("uv")


def _is_junction(p: Path) -> bool:
    """A Windows directory junction (Python 3.11 has no Path.is_junction)."""
    if sys.platform != "win32":
        return False
    try:
        import stat

        st = os.lstat(p)
        return bool(getattr(st, "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003))
    except OSError:
        return False


class RuntimeManager:
    def __init__(self, root: Path | None = None, specs: dict[str, RuntimeSpec] | None = None):
        self.root = Path(root) if root else app_paths().runtimes
        self.specs = specs if specs is not None else load_runtime_manifest()
        self._checked: dict[str, bool] = {}       # runtime -> starts (checked once per process)

    def env_dir(self, rid: str) -> Path:
        return self.root / rid

    def python(self, rid: str) -> Path:
        d = self.env_dir(rid) / "venv"
        return d / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    def _marker(self, rid: str) -> Path:
        return self.env_dir(rid) / "installed.json"

    def is_installed(self, rid: str) -> bool:
        m = self._marker(rid)
        if not (m.exists() and self.python(rid).exists()) or self._checked.get(rid) is False:
            return False
        try:
            rec = json.loads(m.read_text())
        except json.JSONDecodeError:
            return False
        return rec.get("spec_fingerprint") == self._fingerprint(rid)

    def needs_update(self, rid: str) -> bool:
        """Installed by another version of the app, with the same PyTorch: installing it again only changes small packages."""
        if self.is_installed(rid) or not (self._marker(rid).exists() and self.python(rid).exists()):
            return False
        try:
            had = (self.env_dir(rid) / "requirements.lock.txt").read_text(encoding="utf-8").splitlines()
        except OSError:
            return False
        return all(line in had for line in self.lock_lines(rid) if line.split("==")[0] in ("torch", "torchvision"))

    def _fingerprint(self, rid: str) -> str:
        import hashlib

        s = self.specs[rid]
        blob = json.dumps([s.python, s.torch_index, s.extra_index, self.lock_lines(rid), s.archives_no_deps],
                          sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def lock_lines(self, rid: str) -> list[str]:
        """Pinned requirement lines with CUDA local-version suffixes applied."""
        spec = self.specs[rid]
        lines = []
        for raw in (config_dir() / spec.lock).read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            name = line.split("==")[0].split("[")[0].strip().lower()
            suffix = spec.local_versions.get(name)
            if suffix and "==" in line and "+" not in line:
                line += suffix
            lines.append(line)
        return lines

    def status(self, rid: str) -> dict:
        s = self.specs[rid]
        rec = {}
        if self._marker(rid).exists():
            try:
                rec = json.loads(self._marker(rid).read_text())
            except json.JSONDecodeError:
                rec = {}
        update = self.needs_update(rid)
        return {"id": rid, "description": s.description, "installed": self.is_installed(rid), "update": update,
                "approx_size_gb": UPDATE_GB if update else s.approx_size_gb, "manifest_status": s.status,
                "smoke_test": rec.get("smoke_test"), "installed_at": rec.get("at")}

    def worker_env(self) -> dict[str, str]:
        """Environment for worker subprocesses: every cache stays inside the app's folder, and hub downloads are forbidden (the
        weights come from the model manager), so that what they do is provably local."""
        paths = app_paths()
        env = dict(os.environ)
        env["HF_HOME"] = str(paths.models / "hf-cache")
        env["TORCH_HOME"] = str(paths.models / "torch-cache")
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        if sys.platform != "win32":  # not supported by PyTorch on Windows (only prints a warning)
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["HF_HUB_OFFLINE"] = env["TRANSFORMERS_OFFLINE"] = "1"
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        return env

    def install(self, rid: str, log: Callable[[str], None] = print,
                cancel: Callable[[], bool] | None = None) -> None:
        if rid not in self.specs:
            raise RuntimeInstallError(f"Unknown runtime '{rid}'")
        spec = self.specs[rid]
        uv = find_uv()
        if not uv:
            raise RuntimeInstallError("The bundled 'uv' tool is missing; reinstall 2D2VR.")
        d = self.env_dir(rid)
        d.mkdir(parents=True, exist_ok=True)
        env = self._uv_env()
        venv = d / "venv"

        def run(args: list[str]) -> None:
            log("$ " + " ".join(args))
            proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                    text=True, errors="replace", creationflags=_NO_WINDOW)
            assert proc.stdout is not None
            for line in proc.stdout:
                log(line.rstrip())
                if cancel and cancel():
                    proc.kill()
                    raise RuntimeInstallError("Runtime installation cancelled.")
            if proc.wait() != 0:
                raise RuntimeInstallError(f"Command failed ({proc.returncode}): {' '.join(args[:4])} ...")

        run([uv, "python", "install", spec.python])
        self._fix_python_links(log)
        # --allow-existing keeps the installed packages and re-points the venv's interpreter (needed when the
        # data folder moved: the venv's launcher holds the base interpreter's absolute path)
        run([uv, "venv", "--allow-existing", "--python", str(self._managed_python(spec.python) or spec.python),
             str(venv)])
        self._checked.pop(rid, None)
        py = str(self.python(rid))
        idx = ["--index-url", spec.torch_index, "--extra-index-url", "https://pypi.org/simple",
               "--index-strategy", "unsafe-best-match"]
        if spec.extra_index:
            idx += ["--extra-index-url", spec.extra_index]
        req = d / "requirements.lock.txt"
        req.write_text("\n".join(self.lock_lines(rid)) + "\n", encoding="utf-8")
        # sync: exactly these packages; those that only an older version of the app used are removed
        run([uv, "pip", "sync", "--python", py, *idx, str(req)])
        pip_archives = [a for a in spec.archives_no_deps if not a.get("copy_package")]
        if pip_archives:
            run([uv, "pip", "install", "--python", py, "--no-deps", *[a["url"] for a in pip_archives]])
        for a in spec.archives_no_deps:
            if a.get("copy_package"):
                self._copy_package(py, a, log, cancel)
        smoke = None
        if spec.smoke_test:
            r = subprocess.run([py, "-c", spec.smoke_test], capture_output=True, text=True, cwd=workers_dir(),
                               env=self.worker_env(), creationflags=_NO_WINDOW)
            smoke = {"ok": r.returncode == 0, "stdout": r.stdout[-500:], "stderr": r.stderr[-2000:],
                     "cuda": "cuda True" in r.stdout}
            log(f"smoke test: {'OK' if smoke['ok'] else 'FAILED'}\n{r.stderr[-2000:]}")
        self._marker(rid).write_text(json.dumps({
            "spec_fingerprint": self._fingerprint(rid),
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "smoke_test": smoke,
        }, indent=2))
        if smoke and not smoke["ok"]:
            raise RuntimeInstallError(f"Runtime '{rid}' installed but its smoke test failed: "
                                f"{smoke['stderr'].strip().splitlines()[-1:] or ['?']}")

    # ------------------------------------------------------------ moved data folder
    def _uv_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["UV_CACHE_DIR"] = str(self.root / "_uv-cache")
        env["UV_PYTHON_INSTALL_DIR"] = str(self.root / "_python")
        env["UV_PYTHON_PREFERENCE"] = "only-managed"
        env["UV_PYTHON_BIN_DIR"] = str(self.root / "_python" / "bin")  # keep shims out of the user's PATH dirs
        env.pop("VIRTUAL_ENV", None)
        return env

    def _managed_python(self, version: str) -> Path | None:
        """The interpreter of the newest uv-managed CPython ``version`` (e.g. "3.12") in this data folder, from
        its real installation folder (not a version link)."""
        pyroot = self.root / "_python"
        best = None
        if not pyroot.is_dir():
            return None
        for d in pyroot.iterdir():
            if not d.name.startswith(f"cpython-{version}.") or os.path.islink(d) or _is_junction(d):
                continue
            exe = d / ("python.exe" if sys.platform == "win32" else "bin/python3")
            if exe.exists():
                key = tuple(int(x) for x in d.name.split("-")[1].split("+")[0].split(".") if x.isdigit())
                if best is None or key > best[0]:
                    best = (key, exe)
        return best[1] if best else None

    def _fix_python_links(self, log: Callable[[str], None] | None = None) -> None:
        """uv links e.g. cpython-3.12-windows-x86_64-none to the installed patch version with an absolute path
        (a junction on Windows): after the data folder moved, point the broken links at the same folder name
        here."""
        pyroot = self.root / "_python"
        if not pyroot.is_dir():
            return
        for link in pyroot.iterdir():
            if link.exists() or not (os.path.islink(link) or _is_junction(link)):
                continue
            try:
                target = pyroot / Path(os.readlink(link)).name
            except OSError:
                continue
            if not target.exists():
                continue
            try:
                if sys.platform == "win32":
                    os.rmdir(link)                     # removes the junction itself, not its target
                    import _winapi

                    _winapi.CreateJunction(str(target), str(link))
                else:
                    link.unlink()
                    os.symlink(target, link, target_is_directory=True)
                if log:
                    log(f"re-linked {link.name} -> {target}")
            except OSError as e:
                if log:
                    log(f"could not re-link {link.name}: {e}")

    def starts(self, rid: str) -> bool:
        py = self.python(rid)
        if not py.exists():
            return False
        try:
            r = subprocess.run([str(py), "-c", "import sys, encodings"], capture_output=True, timeout=120,
                               creationflags=_NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return r.returncode == 0

    def ensure_working(self, rid: str, log: Callable[[str], None] | None = None) -> bool:
        """Check once per process that an installed runtime's interpreter starts, and repair it when it does
        not because the data folder moved (2.0 renamed %LOCALAPPDATA%\\2D2VR180 to 2D2VR): the venv's launcher
        and uv's version links hold absolute paths. No download. A runtime that cannot be repaired is reported
        as not installed, so Components offers to install it again."""
        if rid in self._checked:
            return self._checked[rid]
        if not (self._marker(rid).exists() and os.path.lexists(self.python(rid))) or rid not in self.specs:
            return False
        ok = self.starts(rid)
        if not ok:
            if log:
                log(f"engine '{rid}' does not start (its folder moved?); repairing it")
            uv = find_uv()
            if uv:
                self._fix_python_links(log)
                base = self._managed_python(self.specs[rid].python)
                r = subprocess.run([uv, "venv", "--allow-existing", "--python",
                                    str(base or self.specs[rid].python), str(self.env_dir(rid) / "venv")],
                                   capture_output=True, text=True, errors="replace", env=self._uv_env(),
                                   creationflags=_NO_WINDOW)
                if log and r.returncode != 0:
                    log(f"repair failed: {(r.stderr or r.stdout)[-400:]}")
                ok = self.starts(rid)
            if log:
                log(f"engine '{rid}' " + ("repaired" if ok else "could not be repaired: install it again in "
                                                                "Components"))
        self._checked[rid] = ok
        return ok

    def _copy_package(self, py: str, archive: dict, log, cancel) -> None:
        """Copies a Python package out of a commit archive, for projects that cannot be installed with pip or whose
        packaging asks for much that is not needed here."""
        import io
        import urllib.request
        import zipfile

        pkg = archive["copy_package"]
        r = subprocess.run([py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                           capture_output=True, text=True, creationflags=_NO_WINDOW)
        if r.returncode != 0:
            raise RuntimeInstallError(f"cannot locate site-packages: {r.stderr[-300:]}")
        site = Path(r.stdout.strip())
        log(f"downloading {archive['url']}")
        req = urllib.request.Request(archive["url"], headers={"User-Agent": "2D2VR-runtime-installer"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = resp.read()
        if cancel and cancel():
            raise RuntimeInstallError("Runtime installation cancelled.")
        dest = site / pkg
        if dest.exists():
            shutil.rmtree(dest)
        n = 0
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                parts = name.split("/", 1)
                if len(parts) < 2 or not parts[1].startswith(pkg + "/") or name.endswith("/") or ".." in parts[1].split("/"):
                    continue
                target = site / parts[1]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
                n += 1
        if not n:
            raise RuntimeInstallError(f"package '{pkg}' not found in {archive['url']}")
        log(f"installed {pkg} ({n} files) into {site}")

    def remove(self, rid: str) -> None:
        d = self.env_dir(rid)
        if d.exists():
            shutil.rmtree(d)

    def unused(self) -> list[str]:
        """Runtimes of older versions this version no longer uses (folders with an installed venv)."""
        if not self.root.exists():
            return []
        return [d.name for d in sorted(self.root.iterdir())
                if d.is_dir() and d.name not in self.specs and (d / "venv").exists()]

    def delete_unused(self) -> None:
        for name in self.unused():
            shutil.rmtree(self.root / name, ignore_errors=True)

    def freeze(self, rid: str) -> list[str] | None:
        """Exact installed package versions, for run reports."""
        if not self.is_installed(rid):
            return None
        uv = find_uv()
        if not uv:
            return None
        r = subprocess.run([uv, "pip", "freeze", "--python", str(self.python(rid))], capture_output=True,
                           text=True, creationflags=_NO_WINDOW)
        return r.stdout.splitlines() if r.returncode == 0 else None
