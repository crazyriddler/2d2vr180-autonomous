import json
import re
from pathlib import Path

from twod2vr.backends.base import JobInput
from twod2vr.selector import select


def choose(ctx, hw, name, **choices):
    kind = "video" if name.endswith("mp4") else "photo"
    return select(JobInput(Path(name), kind, Path(".")), hw, ctx, choices)


def test_the_choices_decide_the_engine(ctx, rtx4080):
    for name in ("a.jpg", "a.mp4"):
        assert choose(ctx, rtx4080, name).backend.id == "front"
        for coverage in ("half", "full"):
            assert choose(ctx, rtx4080, name, coverage=coverage, subject="person").backend.id == "person"
    sel = choose(ctx, rtx4080, "a.jpg", coverage="full")                     # a person if there is one, else the object
    assert sel.backend.id == "person" and [b.id for b in sel.others] == ["object"] and not sel.notes
    assert not choose(ctx, rtx4080, "a.mp4", coverage="full").others
    assert choose(ctx, rtx4080, "a.jpg", coverage="half", subject="object").backend.id == "object"
    assert sel.to_dict()["choices"]["coverage"] == "full" and sel.to_dict()["others"] == ["object"]


def test_what_is_missing_is_explained(ctx, rtx4080):
    ctx.models.delete("infinisplat")
    sel = choose(ctx, rtx4080, "a.mp4")
    assert sel.backend is None and "infinisplat" in str(sel.rejected)
    assert choose(ctx, rtx4080, "a.mp4", coverage="half").backend.id == "person"                    # only the scene needs it there
    assert choose(ctx, rtx4080, "a.mp4", coverage="half", background="scene").backend is None
    ctx.runtimes.missing = {"render-cu124"}
    sel = choose(ctx, rtx4080, "a.jpg", coverage="half", subject="person")
    assert sel.backend is None and "render-cu124" in str(sel.rejected)
    assert choose(ctx, rtx4080, "a.jpg", coverage="half", subject="object").backend.id == "object"


def test_the_graphics_card_must_be_large_enough(ctx, rtx4080):
    rtx4080.gpus[0].total_mib = 12_282
    assert choose(ctx, rtx4080, "a.jpg").backend.id == "front"
    sel = choose(ctx, rtx4080, "a.jpg", coverage="full", subject="person")
    assert sel.backend is None and "14 GB" in str(sel.rejected) and "12.0 GB" in str(sel.rejected)
    rtx4080.gpus[0].total_mib = 6144
    sel = choose(ctx, rtx4080, "a.jpg")
    assert sel.backend is None and "8 GB" in str(sel.rejected)


def test_runtime_manager_state(tmp_path):
    from twod2vr.runtimes import RuntimeManager, load_runtime_manifest

    specs = load_runtime_manifest()
    assert set(specs) == {"photo-cu128", "render-cu124"}
    gs = next(p for p in RuntimeManager(tmp_path, specs).lock_lines("render-cu124") if p.startswith("gsplat=="))
    assert gs == "gsplat==1.5.3+pt24cu124" and specs["render-cu124"].python == "3.10"     # the prebuilt wheel
    for s in specs.values():
        lines = RuntimeManager(tmp_path, specs).lock_lines(s.id)
        assert len(lines) >= 20 and all("==" in p for p in lines), "runtimes must install an exact lock"
        torch_line = next(p for p in lines if p.startswith("torch=="))
        assert "+cu" in torch_line
        for a in s.archives_no_deps:   # commit archives, or prebuilt wheels pinned to a commit
            assert ("/archive/" in a["url"] and len(a["url"].rsplit("/", 1)[1]) == 44) or \
                (re.search(r"/raw/[0-9a-f]{40}/", a["url"]) and a["url"].endswith(".whl")), a["url"]
    rm = RuntimeManager(tmp_path, specs)
    assert not rm.is_installed("photo-cu128")
    py = rm.python("photo-cu128")
    py.parent.mkdir(parents=True)
    py.write_text("")
    (rm.env_dir("photo-cu128") / "installed.json").write_text(
        json.dumps({"spec_fingerprint": rm._fingerprint("photo-cu128")}))
    assert rm.is_installed("photo-cu128")
    specs["photo-cu128"].local_versions["torch"] = "+cu999"  # manifest change invalidates the install
    assert not rm.is_installed("photo-cu128")


def test_an_engine_of_an_earlier_version_only_needs_a_small_update(tmp_path):
    from twod2vr.runtimes import UPDATE_GB, RuntimeManager, load_runtime_manifest

    rm, rid = RuntimeManager(tmp_path, load_runtime_manifest()), "photo-cu128"
    full = rm.status(rid)
    assert not full["installed"] and not full["update"] and full["approx_size_gb"] > 5
    rm.python(rid).parent.mkdir(parents=True)
    rm.python(rid).write_text("")
    (rm.env_dir(rid) / "installed.json").write_text(json.dumps({"spec_fingerprint": "of 2.0"}))
    lock = rm.env_dir(rid) / "requirements.lock.txt"
    lock.write_text("\n".join([*rm.lock_lines(rid)[3:], "transformers==4.46.3"]))
    old = rm.status(rid)
    assert not old["installed"] and old["update"] and old["approx_size_gb"] == UPDATE_GB < 0.5
    lock.write_text("torch==2.4.1+cu124\ntorchvision==0.19.1+cu124")                 # another PyTorch: all of it again
    assert not rm.status(rid)["update"] and rm.status(rid)["approx_size_gb"] == full["approx_size_gb"]
    (rm.env_dir(rid) / "installed.json").write_text(json.dumps({"spec_fingerprint": rm._fingerprint(rid)}))
    assert rm.status(rid)["installed"] and not rm.status(rid)["update"]


def test_low_disk_job_failure(ctx, rtx4080, photo):
    from twod2vr.jobs import Job, JobOptions, JobRunner

    rtx4080.disk_free_mib = 10
    job = Job(photo, JobOptions())
    rep = JobRunner(ctx, rtx4080).run(job)
    assert rep["status"] == "failed" and rep["error"]["code"] == "low_disk"


def test_upstream_lock_complete():
    lock = json.loads((Path(__file__).resolve().parents[2] / "config" / "upstream-lock.json").read_text())
    for r in lock["repositories"]:
        assert len(r["commit"]) == 40 and r["code_license"] and r["category"] in lock["license_categories"]
        assert r["gpu_smoke_test"]
    from twod2vr.backends import all_backends

    names = {r["name"] for r in lock["repositories"]}
    for b in all_backends():
        assert b.upstream and set(b.upstream) <= names, b.id
    # the code that the runtime copies is the one that was read
    commits = {r["commit"] for r in lock["repositories"] + lock["auxiliary_archives"]}
    from twod2vr.runtimes import load_runtime_manifest

    for spec in load_runtime_manifest().values():
        for a in spec.archives_no_deps:
            sha = re.search(r"[0-9a-f]{40}", a["url"]).group()
            assert sha in commits or "gsplat" in a["url"], a["url"]


def test_copy_package_installs_subpackages_from_archive(tmp_path, monkeypatch):
    """Projects that are not made to be installed: only their package is copied, whole."""
    import io
    import sys
    import urllib.request
    import zipfile

    from twod2vr.runtimes import RuntimeManager

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("repo-abc/net/__init__.py", "")
        z.writestr("repo-abc/net/modules/layers.py", "X = 1\n")
        z.writestr("repo-abc/demo.py", "")
        z.writestr("repo-abc/third_party/x.py", "")

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Resp(buf.getvalue()))
    site = tmp_path / "site"
    site.mkdir()
    import subprocess

    real_run = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0, "stdout": str(site),
                                                                          "stderr": ""})())
    rm = RuntimeManager(root=tmp_path / "rt", specs={})
    rm._copy_package(sys.executable, {"url": "https://x/archive/abc.zip", "copy_package": "net"}, lambda m: None, None)
    assert (site / "net" / "modules" / "layers.py").read_text() == "X = 1\n"
    assert not (site / "demo.py").exists() and not (site / "third_party").exists()
    monkeypatch.setattr(subprocess, "run", real_run)


def test_moved_data_folder_relinks_uv_python(tmp_path):
    """2.0 renamed the data folder (2D2VR180 -> 2D2VR): uv's version links point to the old place."""
    import os
    import sys

    import pytest

    from twod2vr.runtimes import RuntimeManager, load_runtime_manifest

    if sys.platform == "win32":
        pytest.skip("symlink variant of the check (Windows uses junctions)")
    old, new = tmp_path / "2D2VR180" / "runtimes", tmp_path / "2D2VR" / "runtimes"
    real = old / "_python" / "cpython-3.12.11-linux-x86_64-gnu"
    (real / "bin").mkdir(parents=True)
    (real / "bin" / "python3").write_text("")
    (old / "_python" / "cpython-3.11.9-linux-x86_64-gnu" / "bin").mkdir(parents=True)
    (old / "_python" / "cpython-3.11.9-linux-x86_64-gnu" / "bin" / "python3").write_text("")
    os.symlink(real, old / "_python" / "cpython-3.12-linux-x86_64-gnu")
    old.parent.rename(new.parent)
    rm = RuntimeManager(new, load_runtime_manifest())
    link = new / "_python" / "cpython-3.12-linux-x86_64-gnu"
    assert not link.exists()                                   # broken by the move
    rm._fix_python_links()
    assert link.exists() and os.readlink(link) == str(new / "_python" / real.name)
    assert rm._managed_python("3.12") == new / "_python" / real.name / "bin" / "python3"
    assert rm.ensure_working("photo-cu128") is False           # not installed: nothing to check


def test_results_of_a_moved_data_folder_point_into_the_job(tmp_path):
    from twod2vr.gui.pages import ResultsPage

    d = tmp_path / "2D2VR" / "jobs" / "20261001-120000-abcdef"
    (d / "export").mkdir(parents=True)
    (d / "export" / "scene.ply").write_text("x")
    old = str(tmp_path / "2D2VR180" / "jobs" / d.name / "export" / "scene.ply")
    rep = ResultsPage.relocate(d, {"outputs": {"scene_ply": old, "gaussians": 5, "splat": None}})
    assert rep["outputs"] == {"scene_ply": str(d / "export" / "scene.ply"), "gaussians": 5, "splat": None}
