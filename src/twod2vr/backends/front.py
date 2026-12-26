"""Front: a photo or a video of anything, as splats seen from where it was taken (workers/front_worker.py).

MoGe-3 measures every picture in metres, Sapiens2 gives people their own relief, InfiniDepth draws the fine relief and the
edges on top of that measurement, and InfiniSplat turns the points into splats. A photo is then corrected against its own
pixels (workers/fit_worker.py). Nothing is invented but a narrow strip behind the silhouettes, so that a small movement of
the head opens no gaps.
"""

from __future__ import annotations

from .. import plans
from .base import DYNAMIC, SINGLE_VIEW, BackendResult
from .engine import POINTMAP, RENDERER, SEG, Engine, Run, front_request, lighter_front


class FrontBackend(Engine):
    id = engine = "front"
    display_name = "Front — what the camera saw, in 3D"
    inputs = ("photo", "video")
    capabilities = frozenset({SINGLE_VIEW, DYNAMIC})
    upstream = ["infinisplat", "moge", "sapiens2", "gsplat"]
    commercial_use = False                                  # InfiniSplat: companies must register each project
    description = "Photos and videos of anything: splats with real depth, to look at from the front (InfiniSplat, MoGe-3, Sapiens2)."

    def required(self, choices):
        return ["infinisplat"]

    def optional(self, choices):
        return [SEG, POINTMAP, RENDERER]

    def min_vram_gb(self, options):
        return 8

    def disk(self, kind, options, frames):
        if kind == "photo":
            return 2 * 2**30
        grid = plans.FRONT_VIDEO[plans.clean(options)["quality"]]["grid"]
        return 2.2 * frames * plans.splats_per_frame(grid) * plans.BYTES_PER_SPLAT

    def clip(self, options, fps, duration):
        return *plans.front_clip(options, fps, duration), 1536

    def make(self, run: Run) -> BackendResult:
        r = run.worker("front", front_request(run, run.quality), lighter_front(run))
        run.keep("relief", r["outputs"].get("relief"))
        if run.photo:
            splats, fitted = run.fit(r["outputs"]["splats"], plans.FRONT_PHOTO[run.quality]["fit"])
            saved, rep = run.save_photo(splats, sheet=True), r["report"]
            lens = rep.get("lens") or {}
            if lens.get("exif_deg") and abs(lens["used_deg"] - lens["exif_deg"]) > 0.5:
                run.warnings.append("The lens written in the photo was not used: " + lens["note"])
            return run.result(saved, f"{rep['splats']:,} splats are what the photo shows, with predicted depth (inferred). {rep['hidden']:,} go on "
                                     "right behind the silhouettes with the colours next to them (not seen, marked unknown).",
                              fit=fitted, report=rep)
        saved = run.save_clip(r, sheet=True, scale=r.get("scale"), scale_from=r.get("scale_from"), grid=r.get("grid"))
        return run.result(saved, f"{saved['count']:,} splats in every frame: what the frame shows, with predicted depth (inferred), and a narrow "
                                 "strip behind the silhouettes. Nothing else that a frame hides is made up.",
                          scale=r.get("scale"), scale_from=r.get("scale_from"), fov_x=r.get("fov_x"), grid=r.get("grid"))
