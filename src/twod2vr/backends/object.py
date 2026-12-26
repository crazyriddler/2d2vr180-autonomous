"""The main object or animal of a photo, whole, from all sides (workers/object_worker.py).

BiRefNet cuts it out and TripoSplat imagines all of it as splats. TripoSplat does not say from where it was seen, so the
photo's own viewpoint is found by drawing the object until it matches; MoGe-3 says how big it is. Then its colours are
corrected against the photo and, if wanted, the scene is rebuilt behind it.
"""

from __future__ import annotations

from .. import plans
from .base import ANIMAL, NOVEL_VIEW_COMPLETION, OBJECT_CENTRIC, SINGLE_VIEW, BackendResult
from .engine import RENDERER, Engine, Run


class ObjectBackend(Engine):
    id = engine = "object"
    display_name = "360° of an object or animal"
    inputs = ("photo",)
    capabilities = frozenset({SINGLE_VIEW, OBJECT_CENTRIC, ANIMAL, NOVEL_VIEW_COMPLETION})
    upstream = ["triposplat", "dinov3", "birefnet", "moge", "gsplat"]
    commercial_use = True
    description = "Photos of an object or an animal: all of it in splats, placed where the photo saw it (TripoSplat, BiRefNet, MoGe-3)."

    def required(self, choices):
        return ["triposplat", "birefnet"] + (["infinisplat"] if choices["background"] == "scene" else [])

    def optional(self, choices):
        return [RENDERER]

    def min_vram_gb(self, options):
        return 8

    def availability(self, ctx, hw, options=None):
        av = super().availability(ctx, hw, options)
        if ctx.license_profile == "commercial" and plans.clean(options or {})["background"] == "scene":
            av.ok = False
            av.reasons.append("licence: the scene around is made with a model for personal and research use only")
        return av

    def make(self, run: Run) -> BackendResult:
        p, photo = plans.OBJECT[run.quality], str(run.inp.frames[0])
        r = run.worker("object", {
            "image": photo, "fov_x": run.options.get("hfov_deg"), "moge_path": run.moge(), "birefnet_path": run.file("birefnet"),
            "flow_path": run.file("triposplat", "diffusion_models/triposplat_fp16.safetensors"),
            "decoder_path": run.file("triposplat", "vae/triposplat_vae_decoder_fp16.safetensors"),
            "dino_path": run.file("triposplat", "clip_vision/dino_v3_vit_h.safetensors"), "vae_path": run.file("triposplat", "vae/flux2-vae.safetensors"),
            "splats": p["splats"], "steps": p["steps"], "guidance": 3.0, "seed": 42, "moge_max_side": 1536},
            [("fewer splats", {"splats": 131_072}), ("a quarter of the splats", {"splats": 65_536})])
        made, rep = r["outputs"], r["report"]
        run.keep("around", made.get("around"))
        if rep.get("cut_by"):
            run.warnings.append("The object is cut by the edge of the photo; the part outside is imagined too.")
        if rep.get("overlap", 1) < 0.75:
            run.warnings.append(f"What was imagined does not match the photo's outline well ({rep['overlap']:.0%}): look at it from the front before "
                                "trusting the rest.")
        splats, mask, behind = made["splats"], made["mask"], None
        if run.choices["background"] == "scene":
            joined, relief = run.scene({"mask": mask}, rep["fov_x"], r)
            splats, mask, behind = joined["outputs"]["splats"], None, joined["scene_scale"]
            run.keep("relief", relief)
        splats, fitted = run.fit(splats, p["fit"], mask)
        note = (f"{r['count']:,} splats of the object: the side that the photo shows (inferred) and the rest, imagined by an AI (generative)."
                + (" The scene around is what the photo shows; what the object hid of it is a soft filling (unknown)." if behind else ""))
        return run.result(run.save_photo(splats, sheet=bool(behind)), note, report=rep, fit=fitted, scene_scale=behind)
