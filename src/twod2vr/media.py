"""Photos and videos in: what kind of file it is, what FFmpeg says of it, its frames, its sound and the lens in its EXIF."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mts", ".m2ts", ".wmv", ".mpg", ".mpeg"}

_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


class MediaError(Exception):
    """Invalid, unsupported or corrupted input media."""


def find_ffmpeg() -> str | None:
    """Bundled FFmpeg first, then the imageio-ffmpeg wheel, then PATH."""
    from .paths import bundled_bin_dir

    override = os.environ.get("TWOD2VR_FFMPEG")
    if override and Path(override).exists():
        return override
    exe = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    cand = bundled_bin_dir() / exe
    if cand.exists():
        return str(cand)
    try:
        import imageio_ffmpeg  # type: ignore

        path = imageio_ffmpeg.get_ffmpeg_exe()
        if path and Path(path).exists():
            return path
    except Exception:
        pass
    return shutil.which("ffmpeg")


def require_ffmpeg() -> str:
    ff = find_ffmpeg()
    if not ff:
        raise MediaError("FFmpeg is not available; video input/output is disabled.")
    return ff


def classify_path(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return "photo"
    if ext in VIDEO_EXTS:
        return "video"
    raise MediaError(f"Unsupported file type '{ext}'. Supported: images "
                     f"{sorted(IMAGE_EXTS)} and videos {sorted(VIDEO_EXTS)}.")


# ---------------------------------------------------------------- images

def load_image(path: Path, max_side: int | None = None) -> np.ndarray:
    """Load an image as uint8 RGB (H, W, 3), honouring EXIF orientation."""
    from PIL import ImageOps

    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            if max_side and max(im.size) > max_side:
                s = max_side / max(im.size)
                im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
            arr = np.asarray(im, dtype=np.uint8).copy()
    except (OSError, SyntaxError, ValueError) as e:
        raise MediaError(f"Cannot decode image {path.name}: {e}") from e
    if arr.ndim != 3 or arr.shape[0] < 8 or arr.shape[1] < 8:
        raise MediaError(f"Image {path.name} is too small ({arr.shape[1]}x{arr.shape[0]}).")
    return arr


# ---------------------------------------------------------------- video

@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration_s: float | None
    codec: str | None
    rotation: int = 0

    @property
    def est_frames(self) -> int | None:
        return int(round(self.duration_s * self.fps)) if self.duration_s else None


_DUR_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VID_RE = re.compile(r"Stream #\S+.*?Video:\s*([^\s,]+).*?,\s*(\d{2,5})x(\d{2,5})")
_FPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*fps")
_TBR_RE = re.compile(r"(\d+(?:\.\d+)?)\s*tbr")
_ROT_RE = re.compile(r"(?:rotate\s*:\s*|rotation of\s*)(-?\d+(?:\.\d+)?)")


def parse_ffmpeg_probe(stderr: str) -> VideoInfo:
    m = _VID_RE.search(stderr)
    if not m:
        raise MediaError("No video stream found (file is corrupted or not a video).")
    codec, w, h = m.group(1), int(m.group(2)), int(m.group(3))
    line = stderr[m.start(): stderr.find("\n", m.start())]
    fm = _FPS_RE.search(line) or _TBR_RE.search(line)
    fps = float(fm.group(1)) if fm else 30.0
    dur = None
    dm = _DUR_RE.search(stderr)
    if dm:
        dur = int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3))
    rot = 0
    rm = _ROT_RE.search(stderr)
    if rm:
        rot = int(round(float(rm.group(1)))) % 360
    if rot in (90, 270):  # ffmpeg autorotates on decode
        w, h = h, w
    return VideoInfo(width=w, height=h, fps=fps, duration_s=dur, codec=codec, rotation=rot)


def probe_video(path: Path) -> VideoInfo:
    ff = require_ffmpeg()
    if not path.exists():
        raise MediaError(f"File not found: {path}")
    proc = subprocess.run([ff, "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                          errors="replace", creationflags=_NO_WINDOW)
    return parse_ffmpeg_probe(proc.stderr)


def still(path: Path, seconds: float = 0.0, max_side: int = 640) -> bytes | None:
    """A small JPEG of a video at that moment, to show where it starts; None if it cannot be read."""
    ff = find_ffmpeg()
    if not ff:
        return None
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-ss", f"{max(seconds, 0):.3f}", "-i", str(path), "-frames:v", "1", "-vf",
           f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'", "-f", "image2pipe", "-c:v", "mjpeg", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout or None


def extract_frames_fps(path: Path, out_dir: Path, fps: float, max_frames: int,
                       max_side: int | None = None, start_s: float = 0.0, ext: str = "png") -> list[Path]:
    """Frames at a fixed rate in a single FFmpeg pass, from ``start_s`` seconds on (``ext`` "jpg": high-quality JPEG, a fifth
    of the disk of PNG for long videos)."""
    ff = require_ffmpeg()
    out_dir.mkdir(parents=True, exist_ok=True)
    vf = f"fps={fps}"
    if max_side:
        vf += f",scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'"
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-y"] + (["-ss", f"{start_s:.3f}"] if start_s > 0 else []) + \
        ["-i", str(path), "-vf", vf, "-frames:v", str(max_frames)] + (["-q:v", "2"] if ext == "jpg" else []) + \
        [str(out_dir / f"frame_%05d.{ext}")]
    r = subprocess.run(cmd, capture_output=True, text=True, creationflags=_NO_WINDOW)
    frames = sorted(out_dir.glob(f"frame_*.{ext}"))
    if r.returncode != 0 or not frames:
        raise MediaError(f"Frame extraction failed: {r.stderr.strip()[-300:]}")
    return frames


def find_cuts(frames: list[Path]) -> list[int]:
    """Where a new shot begins in consecutive frames of a video: their numbers. A flash is not a cut."""
    from concurrent.futures import ThreadPoolExecutor

    def small(p):
        with Image.open(p) as im:
            im.draft("L", (64, 64))                                 # JPEG: decoded at an eighth of its size
            return np.asarray(im.convert("L").resize((64, 64), Image.BOX), np.float32)

    with ThreadPoolExecutor(8) as pool:
        seen = list(pool.map(small, frames))
    n = len(seen)
    change = lambda a, b: float(np.abs(seen[a] - seen[b]).mean())                                     # noqa: E731
    steps = [change(i - 1, i) for i in range(1, n)]
    much = max(20.0, 3.0 * (float(np.median(steps)) + 1.0)) if steps else 0.0

    def stays(i):
        """After the jump to frame i, things do not go back to how they were just before, nor were they so shortly before."""
        half = steps[i - 1] / 2
        return all(change(i - 1, j) > half for j in range(i + 1, min(i + 4, n))) and \
            all(change(j, i) > half for j in range(max(0, i - 4), i - 1))

    return [i for i in range(1, n) if steps[i - 1] > much and stays(i)]


def one_shot(count: int, cuts: list[int], shortest: int = 12) -> tuple[int, int]:
    """The part of ``count`` frames that is a single shot: (first, last + 1). It starts where they do, unless a cut comes at
    once (within ``shortest`` frames): then after it."""
    first = 0
    for c in cuts:
        if c - first >= shortest:
            return first, c
        first = c
    return first, count


AUDIO_MIME = {".webm": "audio/webm; codecs=opus", ".m4a": "audio/mp4"}


def extract_audio(path: Path, out_path: Path, start_s: float = 0.0, seconds: float | None = None) -> Path | None:
    """The video's sound from ``start_s`` for ``seconds``: Opus in WebM (plays in every Chromium browser and
    in Qt), else AAC in .m4a. ``out_path``'s suffix is replaced. None when the video has no sound or it cannot
    be read."""
    ff = require_ffmpeg()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    head = [ff, "-hide_banner", "-loglevel", "error", "-y"] + (["-ss", f"{start_s:.3f}"] if start_s > 0 else []) + \
        ["-i", str(path)] + (["-t", f"{seconds:.3f}"] if seconds else []) + ["-vn", "-map", "0:a:0", "-ac", "2"]
    for suffix, codec in ((".webm", ["-c:a", "libopus", "-b:a", "128k"]),
                          (".webm", ["-c:a", "opus", "-strict", "-2", "-ar", "48000", "-b:a", "128k"]),
                          (".m4a", ["-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart"])):
        out = out_path.with_suffix(suffix)
        r = subprocess.run(head + codec + [str(out)], capture_output=True, text=True, errors="replace",
                           creationflags=_NO_WINDOW)
        if r.returncode == 0 and out.exists() and out.stat().st_size >= 64:
            return out
        out.unlink(missing_ok=True)
        if "matches no streams" in r.stderr or "does not contain any stream" in r.stderr:
            return None                     # no sound at all: no point trying other codecs
    return None


def exif_hfov_deg(path: Path) -> float | None:
    """Horizontal field of view (degrees) of a photo as displayed (after its EXIF rotation), from the EXIF
    35 mm-equivalent focal length (diagonal convention, as phones and cameras define it). None without
    EXIF, for implausible values, or for photos cropped after shooting (the focal length then no longer
    matches the frame)."""
    import math

    from PIL import ImageOps

    try:
        with Image.open(path) as im:
            exif = im.getexif()
            ifd = exif.get_ifd(0x8769)
            f35 = ifd.get(0xA405) or exif.get(0xA405)
            ew, eh = ifd.get(0xA002), ifd.get(0xA003)
            sw, sh = im.size
            w, h = ImageOps.exif_transpose(im).size
    except Exception:
        return None
    try:
        f35 = float(f35)
    except (TypeError, ValueError):
        return None
    if not 8 <= f35 <= 800:
        return None
    try:
        if ew and eh and abs((float(ew) / float(eh)) / (sw / sh) - 1) > 0.01:
            return None
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    width_mm = 43.2666 * w / math.hypot(w, h)
    return float(math.degrees(2 * math.atan(width_mm / (2 * f35))))
