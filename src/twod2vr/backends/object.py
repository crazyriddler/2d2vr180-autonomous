"""The main object or animal of a photo, whole, from all sides (workers/object_worker.py).

BiRefNet cuts it out and Idol imagines all of it as splats. The place from where the photo saw it is found by drawing the object
until it matches; MoGe-3 says how big it is. Then its colours are corrected against the photo and, if wanted, the scene is
rebuilt behind it.
"""

from __future__ import annotations

from .. import plans
from .base import ANIMAL, NOVEL_VIEW_COMPLETION, OBJECT_CENTRIC, SINGLE_VIEW, BackendResult
from .engine import RENDERER, Engine, Run, in_front_of


class ObjectBackend(Engine):
    id = engine = "object"
    display_name = "360° of an object or animal"
    inputs = ("photo",)
    capabilities = frozenset({SINGLE_VIEW, OBJECT_CENTRIC, ANIMAL, NOVEL_VIEW_COMPLETION})
    upstream = ["idol", "triposplat", "dinov3", "birefnet", "moge", "gsplat"]
    description = "Photos of an object or an animal: all of it in splats, placed where the photo saw it (Idol, BiRefNet, MoGe-3)."

    def required(self, choices):
        return ["idol", "birefnet"] + (["infinisplat"] if choices["background"] == "scene" else [])

    def optional(self, choices):
        return [RENDERER]

    def min_vram_gb(self, options):
        return 8

    def make(self, run: Run) -> BackendResult:
        p, photo = plans.OBJECT[run.quality], str(run.inp.frames[0])
        r = run.worker("object", {
            "image": photo, "fov_x": run.options.get("hfov_deg"), "moge_path": run.moge(), "birefnet_path": run.file("birefnet"),
            "denoiser_path": run.file("idol", "denoiser.safetensors"), "octree_path": run.file("idol", "decoder.safetensors"),
            "splats_path": run.file("idol", "decoder_gs.safetensors"), "dino_path": run.file("idol", "dino_v3_vit_h.safetensors"),
            "vae_path": run.file("idol", "flux2-vae.safetensors"), "splats": p["splats"], "steps": p["steps"], "tries": p["tries"],
            "guidance": 3.0, "seed": 42, "moge_max_side": 1536}, [("fewer splats", {"splats": 262_144}), ("few splats", {"splats": 65_536})])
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
        else:
            run.up, run.start = rep["up"], in_front_of(rep["centre"], rep["up"], 0)
        splats, fitted = run.fit(splats, p["fit"], mask)
        note = (f"{r['count']:,} splats of the object: the side that the photo shows (inferred) and the rest, imagined by an AI (generative)."
                + (" The scene around is what the photo shows; what the object hid of it is a soft filling (unknown)." if behind else ""))
        return run.result(run.save_photo(splats, sheet=bool(behind)), note, report=rep, fit=fitted, scene_scale=behind)
