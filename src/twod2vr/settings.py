"""User settings persisted as JSON in the app data directory."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from . import plans
from .paths import app_paths


@dataclass
class Settings:
    license_profile: str = "personal_research"   # personal_research | commercial
    coverage: str = plans.DEFAULTS["coverage"]   # what to make: see plans.py
    subject: str = plans.DEFAULTS["subject"]
    background: str = plans.DEFAULTS["background"]
    quality: str = plans.DEFAULTS["quality"]
    output_dir: str = ""                         # also copy results here ("" = keep in jobs folder)
    hf_token: str = ""                           # only for gated models; stored locally, never uploaded
    setup_completed: bool = False
    vr_help_seen: bool = False
    check_updates: bool = False                  # no network access unless the user enables it
    video_seconds: float = 0.0                   # seconds of a video that are used (0 = as much as possible)
    video_fps: float = 0.0                       # frames per second, Front only (0 = the video's own, up to 30)
    video_start_s: float = 0.0                   # where to start in the video

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or app_paths().settings_file
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        known = {f.name for f in fields(cls)}
        s = cls(**{k: v for k, v in raw.items() if k in known})
        s.sanitize()
        return s

    def sanitize(self) -> None:
        if self.license_profile not in ("personal_research", "commercial"):
            self.license_profile = "personal_research"
        for k, v in plans.clean(asdict(self)).items():
            setattr(self, k, v)
        for k, most in (("video_seconds", 3600.0), ("video_fps", 60.0), ("video_start_s", 86400.0)):
            try:
                setattr(self, k, float(min(max(float(getattr(self, k)), 0.0), most)))
            except (TypeError, ValueError):
                setattr(self, k, 0.0)

    def save(self, path: Path | None = None) -> None:
        path = Path(path or app_paths().settings_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def job_options(self, **overrides):
        from .jobs import JobOptions

        o = JobOptions(coverage=self.coverage, subject=self.subject, background=self.background, quality=self.quality,
                       license_profile=self.license_profile, output_dir=self.output_dir or None,
                       video_seconds=self.video_seconds, video_fps=self.video_fps, video_start_s=self.video_start_s)
        for k, v in overrides.items():
            setattr(o, k, v)
        return o
