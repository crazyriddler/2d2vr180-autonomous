"""What the three engines of 2D2VR 3.0 share: which models and runtimes they need, a run of workers one after the other
(each in its own process, so that only one network at a time takes memory), and the files the app gets at the end."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import plans, splv
from ..scene import write_gaussian_ply, write_splat
from .base import Backend, BackendContext, BackendError, BackendResult, Estimate, JobInput, run_worker
from .sheet import RENDERER, views_sheet

ENGINE = "photo-cu128"
MOGE = ("moge-3-vitg", "moge-3-vitl")                      # any of them; the best that is installed
SEG, POINTMAP = "sapiens2-seg-0.4b", "sapiens2-pointmap-1b"
SCRIPTS = {"front": "front_worker.py", "body": "body_worker.py", "views": "views_worker.py", "learn": "train_worker.py",
           "object": "object_worker.py", "scene": "front_worker.py", "join": "join_worker.py", "fit": "fit_worker.py",
           "sheet": "render_worker.py"}
IN_RENDERER = ("learn", "fit")                              # these need gsplat; the others run in the main engine


def in_front_of(centre, up, steepest: float) -> np.ndarray:
    """Where the viewers start with a subject that has nothing around it (camera to world, in the frame of the picture's
    camera): upright, turned to its middle and as far as the picture was taken; from the same place too, unless that is
    more than ``steepest`` degrees above or below it."""
    c, u = np.asarray(centre, np.float64), np.asarray(up, np.float64) / np.linalg.norm(up)
    far, ahead = np.linalg.norm(c), c - (c @ u) * u
    e = np.clip(np.arctan2(-(c @ u), np.linalg.norm(ahead)), -np.radians(steepest), np.radians(steepest))
    if np.linalg.norm(ahead) < 0.1 * far:                   # seen from right above: what is at the top of the picture is ahead
        ahead = u[1] * u - [0, 1, 0]
    ahead = ahead / np.linalg.norm(ahead)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([np.cross(ahead, u), -u, ahead], 1)
    c2w[:3, 3] = c - far * (np.cos(e) * ahead - np.sin(e) * u)
    return c2w


def installed(ctx: BackendContext, mid: str) -> bool:
    return mid in ctx.models.entries and ctx.models.is_installed(mid)


class Engine(Backend):
    """An adapter to some workers. Subclasses say what they need and implement ``make(run)``."""

    runtime_id = ENGINE
    maturity = "experimental"
    engine: str = ""                                        # its name in plans.py

    def required(self, choices: dict) -> list[str]:
        """Models without which it cannot work (besides MoGe-3)."""
        return []

    def runtimes(self, choices: dict) -> list[str]:
        return [ENGINE]

    def optional(self, choices: dict) -> list[str]:
        """Models and runtimes that make the result better."""
        return []

    def make(self, run: "Run") -> BackendResult:
        raise NotImplementedError

    # ---------------------------------------------------------------- the contract of base.py
    def model_ids(self, options: dict) -> list[str]:
        return self.required(plans.clean(options))

    def availability(self, ctx, hw, options=None):
        choices = plans.clean(options or {})
        av = super().availability(ctx, hw, choices)
        if not any(installed(ctx, m) for m in MOGE):
            av.missing_models.append(MOGE[-1])
            av.reasons.append("models not installed: MoGe-3 (the measured depth)")
        for rid in self.runtimes(choices):
            if rid != self.runtime_id and not ctx.runtimes.is_installed(rid):
                av.missing_runtimes.append(rid)
                av.reasons.append(f"runtime '{rid}' not installed")
        av.better_with = [i for i in self.optional(choices)
                          if not (ctx.runtimes.is_installed(i) if i == RENDERER else installed(ctx, i))]
        av.ok = not av.reasons
        return av

    def estimate(self, inp: JobInput, hw, options: dict) -> Estimate:
        n = len(inp.frames) or 1
        return Estimate(plans.seconds(self.engine, inp.kind, options, n), self.min_vram_gb(options), round(self.disk(inp.kind, options, n) / 2**30, 2),
                        ["estimate for an RTX 4080"])

    def disk(self, kind: str, options: dict, frames: int) -> float:
        """Bytes a job needs while it runs."""
        return 2 * 2**30

    def run(self, inp, ctx, options, progress, cancel) -> BackendResult:
        return self.make(Run(self, inp, ctx, options, progress, cancel))

    def cleanup(self, inp: JobInput) -> None:
        """Frames, generated views and unfinished splats take gigabytes; the reports, pictures and logs stay."""
        super().cleanup(inp)
        shutil.rmtree(inp.work_dir / "frames", ignore_errors=True)
        for p in inp.work_dir.glob("audio.*"):
            p.unlink(missing_ok=True)
        work = inp.work_dir / "work"
        if work.is_dir():
            for p in sorted(work.rglob("*"), reverse=True):                 # what is inside a folder comes before it
                if p.is_dir():
                    if not any(p.iterdir()):
                        p.rmdir()
                elif p.suffix not in (".json", ".log", ".jpg", ".png") or len(p.relative_to(work).parts) > 2:
                    p.unlink(missing_ok=True)


class Run:
    """One job of an engine."""

    def __init__(self, engine: Engine, inp: JobInput, ctx: BackendContext, options: dict, progress, cancel):
        self.engine, self.inp, self.ctx, self.options, self.tell, self.cancel = engine, inp, ctx, options, progress, cancel
        self.choices, self.quality = plans.clean(options), plans.clean(options)["quality"]
        self.photo, self.n = inp.kind == "photo", max(1, len(inp.frames))
        self.log = options.get("log") or (lambda m: None)
        self.work, self.exported = inp.work_dir / "work", inp.work_dir / "export"
        for folder in (self.work, self.exported):
            folder.mkdir(parents=True, exist_ok=True)
        self.models: dict[str, dict] = {}
        self.env: dict = {}
        self.warnings: list[str] = []
        self.files: dict[str, str] = {}
        self.stages: list[dict] = []
        self.up: list[float] | None = None                  # the vertical, if an engine measured it
        self.start: np.ndarray | None = None                # where the viewers start, if not where the picture was taken
        plan = plans.stages(engine.engine, inp.kind, options, self.n)
        self.part, total, at = {}, sum(s for _, s in plan), 0.0
        for name, secs in plan:
            self.part[name] = (at / total, (at + secs) / total)
            at += secs
        need, free = engine.disk(inp.kind, options, self.n), shutil.disk_usage(self.work).free
        if free < need:
            raise BackendError(f"Not enough disk space: about {need / 2**30:.0f} GB needed while it works, {free / 2**30:.1f} GB free. "
                               "Free some space" + ("." if self.photo else " or use a shorter part of the video."), code="low_disk")
        self.log(plans.about(inp.kind, options, engine.engine, self.n))

    # ---------------------------------------------------------------- models
    def file(self, mid: str, name: str | None = None) -> str | None:
        """Path of a model's file (its only one, or the one with this name in the manifest); None when not installed."""
        if not installed(self.ctx, mid):
            return None
        if mid not in self.models:
            st = self.ctx.models.status(mid)
            self.models[mid] = {"id": mid, **{k: st[k] for k in ("revision", "license", "hash_status")}}
        paths = self.ctx.models.paths(mid)
        return str(paths[name] if name else next(iter(paths.values())))

    def moge(self, prefer: str | None = None) -> str:
        mid = next(m for m in ((prefer,) if prefer else ()) + MOGE if installed(self.ctx, m))
        return self.file(mid)

    def people(self) -> dict:
        """The two models that give people their own shape; both or none."""
        if installed(self.ctx, SEG) and installed(self.ctx, POINTMAP):
            return {"human_seg": self.file(SEG), "human_pointmap": self.file(POINTMAP)}
        self.log("people get their own shape with the two Sapiens2 models (Components); the scene's depth is used for them")
        return {"human_seg": None, "human_pointmap": None}

    # ---------------------------------------------------------------- workers
    def worker(self, stage: str, request: dict, lighter=()) -> dict:
        """Runs a stage's worker → its result. ``lighter``: (what it means, changes to the request) for each time that the
        graphics card runs out of memory."""
        rid = RENDERER if stage in IN_RENDERER else ENGINE
        request = {**request, "output_dir": str(self.work / stage)}
        lighter, began, python = list(lighter), time.time(), self.ctx.runtimes.python(rid)
        while True:
            try:
                out = run_worker(python, SCRIPTS[stage], request, self.work, self.tell, self.cancel, env=self.ctx.runtimes.worker_env(),
                                 log=self.log, progress_range=self.part[stage])
                break
            except BackendError as e:
                if e.code != "oom" or not lighter:
                    raise
                what, change = lighter.pop(0)
                request.update(change)
                self.warnings.append(f"The graphics card ran out of memory, so this was made with {what}. Closing other programs helps.")
                self.log(self.warnings[-1])
        self.env = self.env or out["env"]
        self.stages.append({"stage": stage, "seconds": round(time.time() - began, 1), "vram_peak_mib": out["result"].get("vram_peak_mib")})
        return out["result"]

    def fit(self, splats: str, plan: dict | None, mask: str | None = None) -> tuple[str, dict | None]:
        """The splats corrected against the photo → (their file, what changed). An improvement: without it the result is
        the same, only a little softer."""
        if not plan or "fit" not in self.part:
            return splats, None
        if not self.ctx.runtimes.is_installed(RENDERER):
            self.log("the splats are not corrected against the photo: that needs the renderer (Components)")
            return splats, None
        try:
            r = self.worker("fit", {"splats": splats, "out": str(self.work / "fitted.npz"), "image": str(self.inp.frames[0]), "mask": mask, **plan})
            return r["outputs"]["splats"] or splats, r["stats"]
        except BackendError as e:
            if e.code == "cancelled":
                raise
            self.warnings.append(f"The splats could not be corrected against the photo ({str(e).splitlines()[0][:200]}).")
            return splats, None

    def scene(self, without: dict, fov_x: float, subject: dict) -> tuple[dict, str | None]:
        """The scene without its subject, joined with the subject that another worker made."""
        q = self.quality
        r = self.worker("scene", {**front_request(self, q), "without": without, "fov_x": fov_x} | ({} if self.photo else {"grid": plans.SCENE_GRID[q]}),
                        lighter=lighter_front(self))
        if self.photo:
            return self.worker("join", {"mode": "photo", "original": r["outputs"]["original"], "scene": r["outputs"]["splats"],
                                        "subject": subject["outputs"]["splats"]}), r["outputs"].get("relief")
        part = lambda x: {"frames_dir": x["outputs"]["frames_dir"], "count": x["count"], "quant": x["quant"]}          # noqa: E731
        joined = self.worker("join", {"mode": "video", "original": r["outputs"]["original"], "subject": part(subject), "scene": part(r),
                                      "camera": subject["camera"], "frames": self.n, "keyframe_interval": self.key_every()})
        for x in (subject, r):
            shutil.rmtree(x["outputs"]["frames_dir"], ignore_errors=True)
        return joined, r["outputs"].get("relief")

    def key_every(self) -> int:
        return max(1, round(self.fps()))

    def fps(self) -> float:
        return float(self.options.get("fps") or self.inp.fps or 30.0)

    # ---------------------------------------------------------------- results
    def keep(self, name: str, path: str | None, as_name: str | None = None) -> None:
        """A picture for the results folder."""
        if path and Path(path).exists():
            to = self.exported / (as_name or Path(path).name)
            shutil.copy2(path, to)
            self.files[name] = str(to)

    def save_photo(self, splats: str, sheet: bool) -> dict:
        """scene.ply and scene.splat, and views_sheet.png if wanted."""
        self.tell(self.part["save"][0], "saving the splats")
        scene = splv.load_splats(Path(splats))
        if len(scene) == 0:
            raise BackendError("No splats came out.", code="empty_output")
        scene.up = self.up
        if self.start is not None:
            scene.cameras.insert(0, replace(scene.cameras[0], c2w=self.start))
        ply = write_gaussian_ply(scene, self.exported / "scene.ply", include_provenance=True)
        splat = write_splat(scene, self.exported / "scene.splat")
        if sheet:
            self.sheet(ply, scene)
        self.tell(1.0, "done")
        return {"scene_ply": ply, "splat": splat, "cameras": [c.to_dict() for c in scene.cameras], "count": len(scene)}

    def sheet(self, ply: Path, scene) -> None:
        """views_sheet.png: the splats from a few places."""
        from ..vr_server import subject_distance

        try:
            self.files["views_sheet"] = str(views_sheet(self.ctx, ply, scene, subject_distance(scene) or 2.0, self.work,
                                                        self.exported / "views_sheet.png", SCRIPTS["sheet"], self.log))
        except Exception as e:  # noqa: BLE001 - only a picture to look at
            self.log(f"no views sheet: {e}")

    def save_clip(self, r: dict, sheet: bool, kinds: np.ndarray | None = None, **notes) -> dict:
        """scene.splv: the frames and the sound in one file; and its first frame as scene.ply and scene.splat. ``kinds``:
        the provenance of the first splats of every frame."""
        from ..media import AUDIO_MIME

        lo, hi = self.part["save"]
        self.tell(lo, "writing the splat video")
        folder, audio, mime = Path(r["outputs"]["frames_dir"]), None, "audio/mp4"
        sound = self.options.get("audio_path")
        if sound and Path(sound).exists():
            audio, mime = Path(sound).read_bytes(), AUDIO_MIME.get(Path(sound).suffix.lower(), mime)

        def chunks():
            for i in range(self.n):
                key = json.loads((folder / f"{i:06d}.bin.json").read_text(encoding="utf-8"))["key"]
                yield (folder / f"{i:06d}.bin").read_bytes(), key
                self.tell(lo + (hi - lo) * (i + 1) / self.n, "writing the splat video")

        header = {"fps": self.fps(), "count": int(r["count"]), "keyframe_interval": self.key_every(), "quant": r["quant"], "camera": r["camera"],
                  "up": self.up, "start": None if self.start is None else self.start.tolist(), "app": "2D2VR", "source": Path(self.inp.path).name, "start_s": self.options.get("video_start_s", 0.0), **notes}
        path = self.exported / "scene.splv"
        splv.codec().write_file(path, header, chunks(), audio=audio, audio_mime=mime)
        first = splv.frame_scene(splv.open_reader(path), 0)
        if kinds is not None:
            first.provenance[:len(kinds)] = kinds
        ply = write_gaussian_ply(first, self.exported / "scene.ply", include_provenance=True)
        splat = write_splat(first, self.exported / "scene.splat")
        if sheet:
            self.sheet(ply, first)
        shutil.rmtree(folder, ignore_errors=True)                   # the frames are in scene.splv now
        if audio is None:
            self.warnings.append("The video has no sound (or it could not be read); the splat video is silent.")
        self.files["splv"] = str(path)
        self.tell(1.0, "done")
        return {"scene_ply": ply, "splat": splat, "cameras": [c.to_dict() for c in first.cameras], "count": int(r["count"]), "splv": path, "audio": audio is not None}

    def result(self, saved: dict, note: str, **extra) -> BackendResult:
        video = {} if self.photo else {"splv": str(saved["splv"]), "frames": self.n, "fps": self.fps(), "splats_per_frame": saved["count"],
                                       "size_mb": round(saved["splv"].stat().st_size / 2**20, 1), "audio": saved["audio"]}
        peaks = [s["vram_peak_mib"] for s in self.stages if s["vram_peak_mib"]]
        return BackendResult(
            backend=self.engine.id, scene_ply=saved["scene_ply"], splat=saved["splat"], cameras=saved["cameras"], metric_scale=True,
            provenance_note=note, vram_peak_mib=max(peaks) if peaks else None, worker_env=self.env, models_used=list(self.models.values()),
            warnings=self.warnings, extra={"engine": self.engine.engine, **self.choices, "splats": saved["count"], "stages": self.stages, **video,
                                           "files": self.files, **extra})


# ------------------------------------------------------------------------------- the front worker, for all three engines

def front_request(run: Run, quality: str) -> dict:
    """The request to front_worker.py for a photo or a clip (without its folder)."""
    base = {"infinisplat_path": run.file("infinisplat"), **run.people(), "fov_x": run.options.get("hfov_deg"), "move": 0.2}
    if run.photo:
        p = plans.FRONT_PHOTO[quality]
        return {**base, "mode": "photo", "moge_path": run.moge(p["moge"]), "image": str(run.inp.frames[0]), "moge_max_side": 1536,
                **{k: p[k] for k in ("grid", "budget", "passes", "refine_steps", "colour_side")}}
    p = plans.FRONT_VIDEO[quality]
    return {**base, "mode": "video", "moge_path": run.moge("moge-3-vitl"), "frames": [str(f) for f in run.inp.frames],
            "cuts": run.inp.cuts, "keyframe_interval": run.key_every(), "hidden_step": plans.HIDDEN_STEP,
            **{k: p[k] for k in ("grid", "moge_max_side", "refine_steps")}}


def lighter_front(run: Run) -> list:
    """What to give up, in order, when the front worker does not fit in the card's memory. A clip goes on from its last
    finished frame, so its grid must not change."""
    if run.photo:
        return [("a coarser relief", {"grid": plans.FRONT_PHOTO["preview"]["grid"], "passes": 1}),
                ("a coarser relief and without the people's own shape", {"human_seg": None, "human_pointmap": None, "colour_side": 1536})]
    return [("the rest of the clip without the people's own shape", {"human_seg": None, "human_pointmap": None}),
            ("the rest of the clip with a smaller depth map", {"moge_max_side": 768, "refine_steps": 1})]
