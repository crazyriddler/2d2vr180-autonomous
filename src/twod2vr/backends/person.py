"""180° and 360° of a person, from one photo or one short video.

  body    MoGe-3, Sapiens2, BiRefNet and SAM 3D Body find the person, cut them out and measure their body and the lens;
  views   4DAnyone draws what cameras all around would have seen at the same time: known cameras, all views together, so
          they agree with each other - which views drawn one by one never do;
  learn   the splats start on the measured surface, are carried by the body and learn from those views and, above all,
          from the original pictures (gsplat);
  scene   if wanted, the scene is rebuilt without the person (front_worker.py) and joined around them.
Whatever no camera filmed is generated, and is marked so.
"""

from __future__ import annotations

import json

import numpy as np

from .. import plans
from .base import DYNAMIC, HUMAN, NOVEL_VIEW_COMPLETION, SINGLE_VIEW, BackendError, BackendResult
from .engine import ENGINE, POINTMAP, RENDERER, SEG, Engine, Run, in_front_of


class PersonBackend(Engine):
    id = engine = "person"
    display_name = "180° / 360° of a person"
    inputs = ("photo", "video")
    capabilities = frozenset({SINGLE_VIEW, DYNAMIC, HUMAN, NOVEL_VIEW_COMPLETION})
    upstream = ["4danyone", "sam-3d-body", "dinov3", "mhr", "birefnet", "moge", "sapiens2", "gsplat"]
    description = ("Photos and videos of a person: consistent views around them and splats learned from those and the original "
                   "(4DAnyone, SAM 3D Body, Sapiens2, BiRefNet, gsplat).")

    def required(self, choices):
        return ["4danyone", "sam-3d-body", "birefnet", SEG] + (["infinisplat"] if choices["background"] == "scene" else [])

    def runtimes(self, choices):
        return [ENGINE, RENDERER]

    def optional(self, choices):
        return [POINTMAP]

    def min_vram_gb(self, options):
        return 14

    def disk(self, kind, options, frames):
        c = plans.clean(options)
        views = plans.view_count(plans.VIEWS[c["coverage"], c["quality"]]) if c["coverage"] != "front" else 24
        return 3 * 2**30 + frames * (views * 1.2e6 + 60e6 * (kind == "video"))

    def clip(self, options, fps, duration):
        return *plans.person_clip(options, fps, duration), 2560

    def make(self, run: Run) -> BackendResult:
        c, q = run.choices, run.quality
        kind, plan, learn = run.inp.kind, plans.VIEWS[c["coverage"], q], plans.LEARN[run.inp.kind][q]
        pictures = {"image": str(run.inp.frames[0])} if run.photo else {"frames": [str(f) for f in run.inp.frames]}
        body = run.worker("body", {
            "mode": kind, **pictures, "fps": run.fps(), "fov_x": run.options.get("hfov_deg"), "moge_path": run.moge("moge-3-vitg" if run.photo else "moge-3-vitl"),
            "human_seg": run.file(SEG), "body_ckpt": run.file("sam-3d-body", "model.ckpt"), "body_rig": run.file("sam-3d-body", "assets/mhr_model.pt"),
            "birefnet_path": run.file("birefnet"), "views": plan, "front_side": 2560})
        found, made = body["report"], body["outputs"]
        run.keep("body", made.get("check"))
        run.up = found["up"]
        if c["background"] != "scene":
            run.start = in_front_of(found["centre"], run.up, 10)
        if found["people"] > 1:
            run.warnings.append(f"There are {found['people']} people: this is made of one of them, the largest and most central.")

        def views(length):
            r = run.worker("views", {
                "rig": made["rig"], "body": made["body"], "source": made["source"], "front_dir": made["front_dir"],
                "checkpoint": run.file("4danyone", "4danyone/model.safetensors"),
                "adapter": run.file("4danyone", "4danyone/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors"),
                "prompt": run.file("4danyone", "4danyone/prompt_context.safetensors"), "vae_path": run.file("4danyone", "4danyone/Wan2.2_VAE.pth"),
                "birefnet_path": run.file("birefnet"), "human_pointmap": run.file(POINTMAP), "clip": length, "seed": 42})
            run.keep("views", r["outputs"].get("sheet"))
            return r

        short = run.photo and q == "preview"
        seen = views(plans.SHORT if short else plans.LONGEST)
        if short and not seen["usable"]:
            run.log("the quick views are not good enough; they are made again with the full length")
            seen = views(plans.LONGEST)
        if not seen["usable"]:
            raise BackendError(f"Only {seen['report']['good_views']} of the {seen['views']} views that were drawn show the person as they are, too few to "
                               "make splats from them. It works best with one person, whole or from the waist up, apart from others and "
                               "well lit. Try another " + ("photo" if run.photo else "part of the video") + ", or choose Front.", code="views_unusable")

        made_of = {"rig": made["rig"], "body": made["body"], "front_dir": made["front_dir"], "views_dir": seen["outputs"]["views_dir"],
                   "views": seen["outputs"]["views"], "relief_dir": seen["outputs"].get("relief_dir"),
                   "vgg": run.file("4danyone", "perceptual/imagenet-vgg-verydeep-19-conv.safetensors"), "keyframe_interval": run.key_every(), "seed": 0}
        fewer = round(0.6 * learn["splats"])
        person = run.worker("learn", {**made_of, **learn}, [(f"{fewer:,} splats", {"splats": fewer, "pixels": 700_000}),
                                                            ("half the detail", {"splats": fewer // 2, "pixels": 500_000})])
        run.keep("around", person["outputs"].get("around"))
        report = {"body": found, "views": seen["report"], "splats": person["report"]}
        behind, joined = None, person
        if c["background"] == "scene":
            with open(made["rig"], encoding="utf-8") as f:
                lens = json.load(f)["filmed"]["fov_x"]
            joined, relief = run.scene({"rig": made["rig"], "front_dir": made["front_dir"]}, lens, person)
            behind = joined["scene_scale"]
            run.keep("relief", relief)
        note = (f"{person['count']:,} splats of the person: what was filmed (inferred: its depth is predicted) and what an AI drew (generative)."
                + (" The scene around is what the picture shows; what the person hid of it is a soft filling (unknown)." if behind else ""))
        extra = {"report": report, "scene_scale": behind}
        if run.photo:
            splats, extra["fit"] = run.fit(joined["outputs"]["splats"], {"steps": 300, "side": 2560} if behind else None)
            return run.result(run.save_photo(splats, sheet=bool(behind)), note, **extra)
        kinds = person["outputs"].get("provenance")
        saved = run.save_clip({**person, **joined}, bool(behind), np.load(kinds) if kinds else None)
        return run.result(saved, note, fov_x=person.get("fov_x"), **extra)
