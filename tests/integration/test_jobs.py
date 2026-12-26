"""Whole jobs with TEST-ONLY stand-ins for the workers (tests/fakes/engines.py): choosing the engine, the worker processes and
their protocol, exporting, validation, reports and what happens when something fails. Every request is compared with what the
real worker reads (tests/contract.py)."""

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from helpers import install_fake_model, synthetic_image, textured_world, write_video
from contract import check_request
from twod2vr.backends import engine as eng
from twod2vr.jobs import Job, JobOptions, JobRunner
from twod2vr.scene import load_scene

REPORT = {"input", "backend", "models", "hardware", "vram_peak_mib", "runtime_s", "outputs", "coverage", "warnings", "selection",
          "timings_s", "status", "app"}
SENT_BY = {"front": "front_worker.py", "scene": "front_worker.py", "body": "body_worker.py", "views": "views_worker.py",
           "learn": "train_worker.py", "object": "object_worker.py", "join": "join_worker.py", "fit": "fit_worker.py"}


def run_job(ctx, hw, path, **kw):
    job, events = Job(Path(path), JobOptions(**kw)), []
    rep = JobRunner(ctx, hw).run(job, events.append)
    assert json.loads((job.dir / "run_report.json").read_text())["status"] == rep["status"]
    for name in set(SENT_BY.values()):
        f = job.dir / "work" / f"{Path(name).stem}_request.json"
        if f.exists():
            check_request(name, json.loads(f.read_text()))
    return job, rep, events


def request(job, worker):
    return json.loads((job.dir / "work" / f"{worker}_worker_request.json").read_text())


def log_of(job):
    return (job.dir / "job.log").read_text(encoding="utf-8")


def stages(rep):
    return [s["stage"] for s in rep["backend"]["extra"]["stages"]]


def clean_after(job):
    """Only reports, logs and small pictures stay in the job's folder."""
    left = [p for p in job.dir.rglob("*") if p.is_file() and "export" not in p.relative_to(job.dir).parts]
    assert all(p.suffix in (".json", ".log", ".jpg", ".png") for p in left), left
    assert not (job.dir / "frames").exists() and not list(job.dir.glob("audio.*"))


# --------------------------------------------------------------------------------------------------- photos, Front

def test_a_photo_seen_from_the_front(ctx, rtx4080, tmp_path):
    from PIL import Image

    exif = Image.Exif()
    exif.get_ifd(0x8769)[0xA405] = 26                                   # the lens, as a phone writes it
    p = tmp_path / "phone.jpg"
    Image.fromarray(synthetic_image(seed=4)).save(p, exif=exif)
    job, rep, events = run_job(ctx, rtx4080, p)
    assert rep["status"] == "succeeded", rep.get("error")
    assert REPORT <= set(rep) and rep["backend"]["id"] == "front" and rep["app"]["name"] == "2D2VR"
    assert rep["backend"]["upstream"]["infinisplat"]["commit"]
    assert stages(rep) == ["front", "fit"]
    req = request(job, "front")
    assert 55 < req["fov_x"] < 75 and req["grid"] == 1_769_472 and req["passes"] == 3 and req["human_seg"] is None
    assert "infinisplat" in req["infinisplat_path"] and "moge-3-vitl" in req["moge_path"]
    out, ex = rep["outputs"], rep["backend"]["extra"]
    sc = load_scene(Path(out["scene_ply"]))
    assert len(sc) == ex["splats"] == 160 * 120 and sc.validate() == [] and sc.metric_scale
    assert Path(out["splat"]).stat().st_size == 32 * len(sc)
    assert Path(out["views_sheet"]).exists() and Path(out["relief"]).exists()
    assert ex["coverage"] == "front" and ex["fit"]["db_after"] > ex["fit"]["db_before"]
    assert {m["id"] for m in rep["models"]} == {"infinisplat", "moge-3-vitl", "sapiens2-seg-0.4b"} - {"sapiens2-seg-0.4b"}
    by = rep["coverage"]["by_splat"]
    assert by["inferred"] == pytest.approx(0.95, abs=0.01) and by["unknown"] == pytest.approx(0.05, abs=0.01) and not by["generative"]
    assert rep["validation"]["source_view"] == "ok" and rep["validation"]["covered_fraction"] > 0.9
    readme = (job.dir / "export" / "README.txt").read_text(encoding="utf-8")
    assert "scene.ply" in readme and "Front, Standard quality" in readme and "A / X smaller" in readme and "do not walk around" in readme
    prog = [e["value"] for e in events if e["event"] == "progress"]
    assert prog == sorted(prog) and prog[-1] == 1.0 and events[-1]["event"] == "finished"
    clean_after(job)


def test_the_qualities_do_different_things(ctx, rtx4080, photo):
    for mid in ("moge-3-vitg", "sapiens2-pointmap-1b"):
        install_fake_model(ctx.models, mid)
    seen = {}
    for q in ("preview", "standard", "maximum"):
        job, rep, _ = run_job(ctx, rtx4080, photo, quality=q)
        assert rep["status"] == "succeeded", rep.get("error")
        fit = job.dir / "work" / "fit_worker_request.json"
        seen[q] = {**request(job, "front"), "fit": json.loads(fit.read_text()) if fit.exists() else None, "s": rep["estimate"]["seconds"]}
        assert seen[q]["human_seg"] and seen[q]["human_pointmap"]
    p, s, m = seen.values()
    assert p["grid"] < s["grid"] < m["grid"] and p["budget"] < s["budget"] < m["budget"] and p["s"] < s["s"] < m["s"]
    assert p["passes"] == 1 and s["passes"] == 3 and p["fit"] is None and s["fit"]["steps"] < m["fit"]["steps"]
    assert "moge-3-vitl" in p["moge_path"] and "moge-3-vitg" in s["moge_path"] and "moge-3-vitg" in m["moge_path"]


def test_a_photo_without_the_optional_parts(ctx, rtx4080, photo, monkeypatch):
    """Without the trainer the splats are not corrected against the photo; if the correction fails, they stay as they were."""
    ctx.runtimes.missing = {"render-cu124"}
    job, rep, _ = run_job(ctx, rtx4080, photo)
    assert rep["status"] == "succeeded" and stages(rep) == ["front"] and rep["backend"]["extra"]["fit"] is None
    assert "not corrected against the photo" in log_of(job) and Path(rep["outputs"]["views_sheet"]).exists()
    ctx.runtimes.missing = set()
    monkeypatch.setenv("FAKE_FAIL", "fit=upstream_error")
    job, rep, _ = run_job(ctx, rtx4080, photo)
    assert rep["status"] == "succeeded" and any("could not be corrected" in w for w in rep["warnings"])


# ------------------------------------------------------------------------------------------- people, 180° and 360°

def test_a_person_from_a_photo_180(ctx, rtx4080, photo):
    install_fake_model(ctx.models, "sapiens2-pointmap-1b")
    job, rep, events = run_job(ctx, rtx4080, photo, coverage="half")
    assert rep["status"] == "succeeded", rep.get("error")
    assert rep["backend"]["id"] == "person" and stages(rep) == ["body", "views", "learn"]
    b, v, t = request(job, "body"), request(job, "views"), request(job, "train")
    assert b["views"] == {"per_layer": 12, "pitches": [10], "span": 180} and b["image"].endswith("frame_00000.png")
    assert b["body_ckpt"].endswith("model.ckpt") and b["body_rig"].endswith("mhr_model.pt") and b["mode"] == "photo"
    assert v["clip"] == 121 and Path(v["checkpoint"]).as_posix().endswith("4danyone/model.safetensors") and v["vae_path"].endswith("Wan2.2_VAE.pth")
    assert "Turbo" in v["adapter"] and v["prompt"].endswith("prompt_context.safetensors") and v["human_pointmap"]
    assert t["steps"] == 12_000 and t["splats"] == 400_000 and "vgg" in t["vgg"] and t["relief_dir"]
    out, by = rep["outputs"], rep["coverage"]["by_splat"]
    assert by["generative"] == pytest.approx(0.5, abs=0.01) and by["inferred"] == pytest.approx(0.5, abs=0.01)
    for k in ("around", "views", "body"):
        assert Path(out[k]).exists()
    assert "views_sheet" not in out and rep["validation"]["source_view"] == "ok"        # only the subject: compared where it is
    # alone, it is looked at upright and straight ahead; the photo's own place is kept too
    sc = load_scene(Path(out["scene_ply"]))
    start, taken = (c.c2w for c in sc.cameras)
    assert sc.up == [0.0, -0.96, 0.28] and np.allclose(-start[:3, 1], sc.up) and np.allclose(taken, np.eye(4))
    ahead = start[:3, :3].T @ (np.array([0.6, 0.1, 1.2]) - start[:3, 3])
    assert abs(ahead[0]) < 1e-9 and np.isclose(np.linalg.norm(ahead), np.linalg.norm([0.6, 0.1, 1.2]))
    assert "imagined" not in rep["coverage"]["note"] and "generative" in rep["coverage"]["note"]
    assert "180°, Standard quality, only the subject" in (job.dir / "export" / "README.txt").read_text(encoding="utf-8")
    prog = [e["value"] for e in events if e["event"] == "progress"]
    assert prog == sorted(prog)
    clean_after(job)


def test_a_person_in_their_scene(ctx, rtx4080, photo):
    """The scene without the person is made with the person's lens, joined and corrected against the whole photo."""
    job, rep, _ = run_job(ctx, rtx4080, photo, coverage="full", background="scene")
    assert rep["status"] == "succeeded", rep.get("error")
    assert stages(rep) == ["body", "views", "learn", "scene", "join", "fit"]
    r = request(job, "front")
    rig = json.loads((job.dir / "work" / "body" / "rig.json").read_text())
    assert r["without"]["rig"].endswith("rig.json") and r["fov_x"] == pytest.approx(rig["filmed"]["fov_x"])
    assert request(job, "fit")["mask"] is None and request(job, "fit")["splats"].endswith("joined.npz")
    ex, sc = rep["backend"]["extra"], load_scene(Path(rep["outputs"]["scene_ply"]))
    assert ex["scene_scale"] == pytest.approx(1.2, rel=0.35)            # the person at 1.2 m where the depth map says 1 m
    assert len(sc) > 160 * 120 and set(np.unique(sc.provenance)) == {1, 2, 3}
    assert sc.up == [0.0, -0.96, 0.28] and len(sc.cameras) == 1 and np.allclose(sc.cameras[0].c2w, np.eye(4))     # seen as it was taken
    assert Path(rep["outputs"]["views_sheet"]).exists() and "soft filling" in rep["coverage"]["note"]


def test_a_quick_preview_is_repeated_with_the_full_length_if_it_is_not_good_enough(ctx, rtx4080, photo, monkeypatch):
    monkeypatch.setenv("FAKE_VIEWS_BAD", "33")
    job, rep, _ = run_job(ctx, rtx4080, photo, coverage="half", quality="preview")
    assert rep["status"] == "succeeded", rep.get("error")
    assert stages(rep) == ["body", "views", "views", "learn"] and request(job, "views")["clip"] == 121
    monkeypatch.delenv("FAKE_VIEWS_BAD")
    job, rep, _ = run_job(ctx, rtx4080, photo, coverage="half", quality="preview")
    assert stages(rep) == ["body", "views", "learn"] and request(job, "views")["clip"] == 33


def test_views_that_do_not_show_the_person_are_not_used(ctx, rtx4080, photo, monkeypatch):
    monkeypatch.setenv("FAKE_VIEWS_BAD", "all")
    job, rep, _ = run_job(ctx, rtx4080, photo, coverage="full", subject="person")
    assert rep["status"] == "failed" and rep["error"]["code"] == "views_unusable"
    assert "1 of the 24 views" in rep["error"]["message"] and "choose Front" in rep["error"]["message"]
    clean_after(job)


def test_the_trainer_uses_fewer_splats_when_the_card_is_full(ctx, rtx4080, photo, monkeypatch):
    monkeypatch.setenv("FAKE_OOM", "learn=splats:300000")
    job, rep, _ = run_job(ctx, rtx4080, photo, coverage="half")
    assert rep["status"] == "succeeded", rep.get("error")
    assert request(job, "train")["splats"] == 240_000 and any("ran out of memory" in w and "240,000" in w for w in rep["warnings"])
    monkeypatch.setenv("FAKE_OOM", "learn=steps:0")
    job, rep, _ = run_job(ctx, rtx4080, photo, coverage="half")
    assert rep["status"] == "failed" and rep["error"]["code"] == "oom"


# ---------------------------------------------------------------------------------------------- objects and animals

def test_a_photo_without_people_goes_to_the_engine_for_objects(ctx, rtx4080, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "body=no_person")
    from PIL import Image

    p = tmp_path / "vase.jpg"
    Image.fromarray(synthetic_image()).save(p)
    job, rep, _ = run_job(ctx, rtx4080, p, coverage="full")
    assert rep["status"] == "succeeded", rep.get("error")
    assert rep["backend"]["id"] == "object" == rep["selection"]["backend"] and stages(rep) == ["object", "fit"]
    assert "engine for objects and animals instead" in log_of(job)
    r, f = request(job, "object"), request(job, "fit")
    assert (r["splats"], r["steps"], r["tries"]) == (524_288, 50, 1) and f["mask"].endswith("mask.png")
    ends = {k: Path(r[k]).name for k in r if k.endswith("_path")}
    assert ends == {"moge_path": ends["moge_path"], "birefnet_path": "model.safetensors", "denoiser_path": "denoiser.safetensors",
                    "octree_path": "decoder.safetensors", "splats_path": "decoder_gs.safetensors", "dino_path": "dino_v3_vit_h.safetensors",
                    "vae_path": "flux2-vae.safetensors"}
    assert rep["coverage"]["by_splat"]["generative"] == pytest.approx(0.5, abs=0.01)
    sc = load_scene(Path(rep["outputs"]["scene_ply"]))                 # upright, from its own height
    assert sc.up == [0.0, -0.8, -0.6] and np.allclose(sc.cameras[0].c2w[:3, :3].T @ ([0, 0, 1.5] - sc.cameras[0].c2w[:3, 3]), [0, 0, 1.5])
    # asked for a person: it says so instead
    job, rep, _ = run_job(ctx, rtx4080, p, coverage="full", subject="person")
    assert rep["status"] == "failed" and rep["error"]["code"] == "no_person"
    # the engine for objects is not installed: the message says what is missing
    ctx.models.delete("idol")
    job, rep, _ = run_job(ctx, rtx4080, p, coverage="full")
    assert rep["status"] == "failed" and "idol" in rep["error"]["message"]


def test_an_object_in_its_scene(ctx, rtx4080, photo):
    job, rep, _ = run_job(ctx, rtx4080, photo, coverage="full", subject="object", background="scene", quality="maximum")
    assert rep["status"] == "succeeded", rep.get("error")
    assert stages(rep) == ["object", "scene", "join", "fit"]
    r = request(job, "front")
    assert r["without"]["mask"].endswith("mask.png") and r["fov_x"] and request(job, "fit")["mask"] is None
    sc = load_scene(Path(rep["outputs"]["scene_ply"]))
    assert sc.up is None and len(sc.cameras) == 1                       # its floor and walls tell what is level
    assert (request(job, "object")["tries"], request(job, "object")["splats"]) == (3, 1_048_576) and rep["backend"]["extra"]["scene_scale"] == pytest.approx(1.5, rel=0.35)


def test_without_the_engine_for_people_the_one_for_objects_is_used_and_said(ctx, rtx4080, photo):
    ctx.models.delete("sam-3d-body")
    job, rep, _ = run_job(ctx, rtx4080, photo, coverage="half")
    assert rep["status"] == "succeeded" and rep["backend"]["id"] == "object"
    assert any("engine for people is not ready" in w and "sam-3d-body" in w for w in rep["warnings"])
    job, rep, _ = run_job(ctx, rtx4080, photo, coverage="half", subject="person")
    assert rep["status"] == "failed" and rep["error"]["code"] == "no_backend"


# --------------------------------------------------------------------------------------------------------- videos

def video_with_sound(tmp_path, seconds=3.0, fps=15):
    """A short video with a moving red square and a 440 Hz tone."""
    import subprocess

    from twod2vr.media import find_ffmpeg

    frames = []
    for i in range(int(seconds * fps)):
        f = textured_world()[:, 100:260].copy()
        f[40:80, 10 + i * 2: 40 + i * 2] = [255, 0, 0]
        frames.append(f)
    silent, out = write_video(tmp_path / "silent.mp4", frames, fps), tmp_path / "clip.mp4"
    subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(silent), "-f", "lavfi",
                    "-i", f"sine=frequency=440:duration={seconds}", "-c:v", "copy", "-c:a", "aac", "-shortest", str(out)], check=True)
    return out


def test_a_video_becomes_a_splat_video_with_sound(ctx, rtx4080, tmp_path):
    from twod2vr.splv import frame_scene, open_reader

    job, rep, events = run_job(ctx, rtx4080, video_with_sound(tmp_path), quality="preview", video_fps=10)
    assert rep["status"] == "succeeded", rep.get("error")
    assert REPORT <= set(rep) and rep["backend"]["id"] == "front"
    assert rep["processing"]["video_fps"] == 10 and rep["processing"]["frames"] == 30 and rep["processing"]["audio"]
    out = rep["outputs"]
    assert out["frames"] == 30 and out["fps"] == 10 and out["audio"] is True
    r = open_reader(out["splv"])
    assert r.frames == 30 and r.fps == 10 and r.count == 160 * 240 and r.header["scale_from"] == "MoGe-3"
    assert r.header["audio"]["mime"].startswith("audio/webm") and len(r.audio()) > 1000
    assert [k for k, (_, _, key) in enumerate(r.header["index"]) if key] == [0, 10, 20]        # a keyframe every second (seeking)

    def red_x(k):                                                       # frames decode in order and at random
        f = r.frame(k)
        red = (f["colors"][:, 0] > 0.8) & (f["colors"][:, 1] < 0.3)
        return float(f["means"][red, 0].mean())
    assert red_x(29) > red_x(0) + 0.1
    first = load_scene(Path(out["scene_ply"]))
    assert len(first) == r.count and np.allclose(first.means, frame_scene(r, 0).means, atol=1e-5)
    req = request(job, "front")
    assert req["grid"] == 230_400 and req["keyframe_interval"] == 10 and req["hidden_step"] == 3 and len(req["frames"]) == 30
    assert "scene.splv" in (job.dir / "export" / "README.txt").read_text(encoding="utf-8") and Path(out["views_sheet"]).exists()
    prog = [e["value"] for e in events if e["event"] == "progress"]
    assert prog == sorted(prog) and prog[-1] == 1.0
    clean_after(job)


def test_video_options_choose_the_part_of_the_video(ctx, rtx4080, videos):
    job, rep, _ = run_job(ctx, rtx4080, videos["dynamic"], video_start_s=1.0, video_seconds=1.0, video_fps=5)
    assert rep["status"] == "succeeded", rep.get("error")
    pr = rep["processing"]
    assert pr["video_start_s"] == 1.0 and pr["frames"] == 5 and pr["video_fps"] == 5
    assert rep["outputs"]["audio"] is False and any("no sound" in w for w in rep["warnings"])


def test_a_person_from_a_video(ctx, rtx4080, tmp_path):
    """At most 121 frames, at the video's own rate; every frame has the same splats, whose origin is in the first frame."""
    from twod2vr.splv import frame_scene, open_reader

    clip = video_with_sound(tmp_path, seconds=10.0)
    job, rep, _ = run_job(ctx, rtx4080, clip, coverage="full", quality="preview", video_fps=5, video_start_s=0.5)
    assert rep["status"] == "succeeded", rep.get("error")
    assert rep["processing"]["video_fps"] == 15 and rep["processing"]["frames"] == 121
    assert "always use the video's own rate" in log_of(job) and stages(rep) == ["body", "views", "learn"]
    assert request(job, "views")["clip"] == 121 and request(job, "train")["keyframe_interval"] == 15
    r, sc = open_reader(rep["outputs"]["splv"]), load_scene(Path(rep["outputs"]["scene_ply"]))
    assert r.header["up"] == sc.up == [0.0, -0.96, 0.28] and np.allclose(r.header["start"], sc.cameras[0].c2w) and len(sc.cameras) == 2
    first = frame_scene(r, 60)                                          # what the app's viewer and the VR player are given
    assert first.up == sc.up and np.allclose(first.cameras[0].c2w, sc.cameras[0].c2w) and np.allclose(first.cameras[1].c2w, np.eye(4))
    assert r.frames == 121 and r.count == len(sc) and rep["coverage"]["by_splat"]["generative"] == pytest.approx(0.5, abs=0.01)
    clean_after(job)


def test_a_person_is_followed_within_one_shot(ctx, rtx4080, tmp_path):
    """The video cuts to another shot after 2 s: 180° uses what comes before, Front all of it."""
    shots = [textured_world(seed=1)[:, 100:260]] * 30 + [textured_world(seed=2)[:, 100:260]] * 30
    clip = write_video(tmp_path / "cut.mp4", shots)
    job, rep, _ = run_job(ctx, rtx4080, clip, coverage="half")
    assert rep["status"] == "succeeded", rep.get("error")
    assert rep["processing"]["frames"] == 30 and any("changes shot" in w for w in rep["warnings"])
    job, rep, _ = run_job(ctx, rtx4080, clip, coverage="half", video_start_s=1.7)
    assert rep["processing"]["video_start_s"] == pytest.approx(2.0, abs=0.07) and 29 <= rep["processing"]["frames"] <= 31
    job, rep, _ = run_job(ctx, rtx4080, clip, quality="preview")
    assert rep["processing"]["frames"] == 60 and rep["processing"]["shots"] == 2 and not any("changes shot" in w for w in rep["warnings"])
    assert json.loads((job.dir / "work" / "front_worker_request.json").read_text())["cuts"] == [30]


def test_a_person_from_a_video_in_their_scene(ctx, rtx4080, videos):
    from twod2vr.splv import open_reader

    job, rep, _ = run_job(ctx, rtx4080, videos["dynamic"], coverage="half", background="scene", video_seconds=0.5)
    assert rep["status"] == "succeeded", rep.get("error")
    assert stages(rep) == ["body", "views", "learn", "scene", "join"]
    req, r = request(job, "front"), open_reader(rep["outputs"]["splv"])
    assert req["grid"] == 260_000 and req["without"]["front_dir"] and req["fov_x"]
    person = request(job, "join")["subject"]["count"]
    assert r.count == person + 160 * 240 and rep["backend"]["extra"]["scene_scale"] > 0
    kinds = load_scene(Path(rep["outputs"]["scene_ply"])).provenance
    assert set(kinds[:person]) == {1, 2} and set(kinds[person:]) == {1}
    clean_after(job)


def test_only_people_can_be_seen_from_all_sides_in_a_video(ctx, rtx4080, videos, monkeypatch):
    job, rep, _ = run_job(ctx, rtx4080, videos["static"], coverage="full", subject="object")
    assert rep["status"] == "failed" and rep["error"]["code"] == "no_backend" and "photos only" in rep["error"]["message"]
    monkeypatch.setenv("FAKE_FAIL", "body=no_person")
    job, rep, _ = run_job(ctx, rtx4080, videos["static"], coverage="full", video_seconds=0.3)
    assert rep["status"] == "failed" and rep["error"]["code"] == "no_person"


def test_the_rate_is_never_above_the_videos_own(ctx, rtx4080, videos):
    job, rep, _ = run_job(ctx, rtx4080, videos["static"], video_fps=30, video_seconds=1.0)
    assert rep["status"] == "succeeded", rep.get("error")
    assert rep["processing"]["video_fps"] == 15 and rep["processing"]["frames"] == 15


def test_out_of_memory_goes_on_with_lighter_settings(ctx, rtx4080, videos, monkeypatch):
    from twod2vr.splv import open_reader

    install_fake_model(ctx.models, "sapiens2-pointmap-1b")
    monkeypatch.setenv("FAKE_VIDEO_OOM_AT", "7")
    job, rep, _ = run_job(ctx, rtx4080, videos["dynamic"], video_fps=5)
    assert rep["status"] == "succeeded", rep.get("error")
    req = request(job, "front")
    assert req["human_seg"] is None and req["grid"] == 451_584 and any("ran out of memory" in w for w in rep["warnings"])
    r = open_reader(rep["outputs"]["splv"])
    assert r.frames == 15 and r.header["index"][7][2]                    # the resumed part starts with a keyframe


def test_cancel_stops_the_worker(ctx, rtx4080, videos, monkeypatch):
    monkeypatch.setenv("FAKE_DELAY", "1")
    job = Job(videos["dynamic"], JobOptions())

    def on_event(ev):
        if ev["event"] == "progress" and "frame" in ev.get("message", ""):
            threading.Timer(0.2, job.cancel).start()

    rep = JobRunner(ctx, rtx4080).run(job, on_event)
    assert rep["status"] == "cancelled" and rep["runtime_s"] < 30
    clean_after(job)


def test_not_enough_disk_for_a_splat_video(ctx, rtx4080, videos, monkeypatch):
    import shutil as sh

    monkeypatch.setattr(eng.shutil, "disk_usage", lambda p: sh._ntuple_diskusage(10**12, 10**12 - 10**6, 10**6))
    job, rep, _ = run_job(ctx, rtx4080, videos["dynamic"])
    assert rep["status"] == "failed" and rep["error"]["code"] == "low_disk" and "shorter part" in rep["error"]["message"]


# ---------------------------------------------------------------------------------------------- what can go wrong

def test_without_a_graphics_card(ctx, no_gpu, photo):
    job, rep, _ = run_job(ctx, no_gpu, photo)
    assert rep["status"] == "failed" and rep["error"]["code"] == "no_backend" and "none found" in rep["error"]["message"]


def test_missing_model(ctx, rtx4080, photo):
    ctx.models.delete("moge-3-vitl")
    job, rep, _ = run_job(ctx, rtx4080, photo)
    assert rep["status"] == "failed" and rep["error"]["code"] == "no_backend" and "MoGe-3" in rep["error"]["message"]


def test_files_that_cannot_be_read(ctx, rtx4080, tmp_path):
    bad, notes = tmp_path / "broken.png", tmp_path / "notes.txt"
    bad.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)
    notes.write_text("x")
    for p in (bad, notes, tmp_path / "missing.jpg"):
        job, rep, _ = run_job(ctx, rtx4080, p)
        assert rep["status"] == "failed" and rep["error"]["code"] == "bad_input"


def test_errors_of_the_workers_are_reported(ctx, rtx4080, photo, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "front=oom")
    job, rep, _ = run_job(ctx, rtx4080, photo)
    assert rep["status"] == "failed" and rep["error"]["code"] == "oom"
    assert sum("ran out of memory" in line for line in log_of(job).splitlines()) == 2        # it tried two lighter ways


def test_job_state_is_final_only_after_report_is_written(ctx, rtx4080, photo, monkeypatch):
    """Regression (Windows CI): the GUI saw state 'succeeded' before run_report.json existed."""
    import twod2vr.jobs as jobs_mod

    job, seen, real_write = Job(photo, JobOptions(quality="preview")), [], Path.write_text

    def spy(self, *a, **k):
        if self.name == "run_report.json":
            seen.append(job.state)                                        # the state while the report is written
        return real_write(self, *a, **k)

    monkeypatch.setattr(jobs_mod.Path, "write_text", spy)
    rep = JobRunner(ctx, rtx4080).run(job)
    assert rep["status"] == "succeeded" and seen == ["running"] and job.state == "succeeded" and job.report is rep


def test_options_of_older_versions_are_ignored():
    o = JobOptions.from_dict({"mode": "fast", "vr180": True, "ipd_mm": 60, "photo_detail": True, "quality": "maximum"})
    assert o.quality == "maximum" and o.coverage == "front" and not hasattr(o, "vr180") and not hasattr(o, "ipd_mm")
