"""What the user's choices mean for the engines (2D2VR 3.0). Plain data and small functions, shared by the engines'
adapters (backends/), the window, the command line and the job report.

  coverage    from where the result can be looked at: "front", "half" (180° around the subject), "full" (360°)
  subject     whose sides are made for 180° and 360°: "person", "object", or "auto" (a person if there is one)
  background  "none": only the subject; "scene": standing in the scene of the photo or video
  quality     "preview", "standard", "maximum"

Every time here is an estimate for an NVIDIA RTX 4080 (16 GB), in seconds.
"""

from __future__ import annotations

import math

COVERAGES = ("front", "half", "full")
SUBJECTS = ("auto", "person", "object")
BACKGROUNDS = ("none", "scene")
QUALITIES = ("preview", "standard", "maximum")
DEFAULTS = {"coverage": "front", "subject": "auto", "background": "none", "quality": "standard"}
CHOICES = {"coverage": COVERAGES, "subject": SUBJECTS, "background": BACKGROUNDS, "quality": QUALITIES}

NAMES = {"front": "Front", "half": "180°", "full": "360°", "auto": "Automatic", "person": "A person",
         "object": "An object or animal", "none": "Only the subject", "scene": "Keep the scene",
         "preview": "Preview", "standard": "Standard", "maximum": "Maximum"}

# ---------------------------------------------------------------------------------------------- Front
# grid: points of the measured relief; budget: most splats; passes: times the photo is measured; fit: how long and at
# what size the splats are corrected against the photo.
FRONT_PHOTO = {
    "preview": {"moge": "moge-3-vitl", "grid": 786_432, "budget": 600_000, "passes": 1, "refine_steps": 2,
                "colour_side": 2560, "fit": None},
    "standard": {"moge": None, "grid": 1_769_472, "budget": 1_500_000, "passes": 3, "refine_steps": 3,
                 "colour_side": 2560, "fit": {"steps": 400, "side": 2560}},
    "maximum": {"moge": None, "grid": 4_000_000, "budget": 3_500_000, "passes": 3, "refine_steps": 3,
                "colour_side": 3840, "fit": {"steps": 800, "side": 3840}},
}
FRONT_VIDEO = {
    "preview": {"grid": 230_400, "moge_max_side": 768, "refine_steps": 1, "per_frame": 0.9},
    "standard": {"grid": 451_584, "moge_max_side": 1024, "refine_steps": 2, "per_frame": 1.5},
    "maximum": {"grid": 589_824, "moge_max_side": 1280, "refine_steps": 3, "per_frame": 2.2},
}
HIDDEN_STEP = 3                 # the strip behind the silhouettes has a splat every so many rows and columns
SCENE_GRID = {"preview": 160_000, "standard": 260_000, "maximum": 260_000}      # the scene behind a person, per frame

# --------------------------------------------------------------------------------------------- People
# The cameras put around the person, on circles at some heights (degrees). Groups of six are drawn together; with
# more than one group a first round of six makes them agree with each other.
VIEWS = {
    ("half", "preview"): {"per_layer": 6, "pitches": [10], "span": 180},
    ("half", "standard"): {"per_layer": 12, "pitches": [10], "span": 180},
    ("half", "maximum"): {"per_layer": 12, "pitches": [0, 30], "span": 180},
    ("full", "preview"): {"per_layer": 12, "pitches": [15], "span": 360},
    ("full", "standard"): {"per_layer": 24, "pitches": [15], "span": 360},
    ("full", "maximum"): {"per_layer": 16, "pitches": [-10, 15, 35], "span": 360},
}
LEARN = {
    "photo": {"preview": {"steps": 5_000, "splats": 200_000}, "standard": {"steps": 12_000, "splats": 400_000},
              "maximum": {"steps": 20_000, "splats": 800_000}},
    "video": {"preview": {"steps": 8_000, "splats": 200_000}, "standard": {"steps": 16_000, "splats": 300_000},
              "maximum": {"steps": 25_000, "splats": 350_000}},
}
LONGEST = 121                   # frames the view network draws at once: 4 to 5 seconds
SHORT = 33                      # a photo's preview stands still for this many
ROUND = {LONGEST: 240, SHORT: 75}           # seconds of a round of six views

# -------------------------------------------------------------------------------------------- Objects
OBJECT = {                      # tries: how often it is imagined; the one that looks most like the photo stays
    "preview": {"splats": 131_072, "steps": 20, "tries": 1, "fit": None},
    "standard": {"splats": 524_288, "steps": 50, "tries": 1, "fit": {"steps": 300, "side": 2048}},
    "maximum": {"splats": 1_048_576, "steps": 50, "tries": 3, "fit": {"steps": 600, "side": 2560}},
}
FASTEST = 30.1                  # frames per second: what the players show steadily and the view network knows
BYTES_PER_SPLAT = 10            # of a splat in a video after compression, for the disk check


def clean(choices: dict) -> dict:
    """The four choices, each a known one: what is missing or unknown becomes the default."""
    return {k: choices.get(k) if choices.get(k) in known else DEFAULTS[k] for k, known in CHOICES.items()}


def engines(kind: str, coverage: str, subject: str) -> list[str]:
    """The engines for a photo or a video, in the order in which they are tried. With "auto" the engine for objects
    takes over when a photo has no person."""
    if coverage == "front":
        return ["front"]
    if subject == "object":
        return ["object"]
    return ["person", "object"] if subject == "auto" and kind == "photo" else ["person"]


# ---------------------------------------------------------------------------------------------- numbers

def rate(fps: float | None) -> float:
    """The video's own rate, or for faster ones a whole fraction of it: skipping frames unevenly makes motion judder."""
    fps = float(fps or 30.0)
    return fps / max(1, math.ceil(fps / FASTEST))


def front_clip(options: dict, fps: float, duration: float | None) -> tuple[float, float]:
    """(frames per second, seconds) of a video seen from the front."""
    own, asked = rate(fps), float(options.get("video_fps") or 0)
    seconds = float(options.get("video_seconds") or 0) or float(duration or 10.0)
    return min(asked, float(fps or asked)) if asked > 0 else own, seconds


def person_clip(options: dict, fps: float, duration: float | None) -> tuple[float, float]:
    """The same for 180° and 360°: always the video's own rate, and as many frames as the view network can take."""
    own = rate(fps)
    seconds = float(options.get("video_seconds") or 0) or float(duration or 10.0)
    return own, min(seconds, LONGEST / own)


def splats_per_frame(grid: int) -> int:
    """How many splats a video frame has (the exact number depends on the picture's shape)."""
    return grid + math.ceil(grid / HIDDEN_STEP ** 2)


def view_count(plan: dict) -> int:
    return plan["per_layer"] * len(plan["pitches"])


def rounds(views: int) -> int:
    return views // 6 + (views > 6)


# ------------------------------------------------------------------------------------------- the stages

def stages(engine: str, kind: str, choices: dict, frames: int = 1) -> list[tuple[str, float]]:
    """What an engine does, one worker after the other, and about how many seconds each takes."""
    c = clean(choices)
    q, behind, photo = c["quality"], c["background"] == "scene", kind == "photo"
    if engine == "front":
        if photo:
            p = FRONT_PHOTO[q]
            out = [("front", {"preview": 25, "standard": 55, "maximum": 90}[q])]
            return out + ([("fit", 15 + p["fit"]["steps"] * (0.03 if q == "standard" else 0.07))] if p["fit"] else []) + [("save", 10)]
        return [("front", 45 + frames * FRONT_VIDEO[q]["per_frame"]), ("save", 5 + 0.03 * frames)]
    if engine == "object":
        p = OBJECT[q]
        out = [("object", 60 + p["tries"] * (12 + 0.9 * p["steps"]))]
        if behind:
            out += [("scene", {"preview": 25, "standard": 50, "maximum": 80}[q]), ("join", 5)]
        return out + ([("fit", 15 + p["fit"]["steps"] * (0.04 if q == "standard" else 0.06))] if p["fit"] else []) + [("save", 8)]
    views, learn = view_count(VIEWS[c["coverage"], q]), LEARN[kind][q]
    clip = SHORT if photo and q == "preview" else LONGEST
    out = [("body", 50 if photo else 60 + 1.2 * frames),
           ("views", 45 + rounds(views) * ROUND[clip] + views * (1 if photo else 0.05 * frames)),
           ("learn", 25 + learn["steps"] * (0.018 + 0.02 * learn["splats"] / 1e6) + (0 if photo else 0.3 * frames))]
    if behind:
        out += [("scene", 60 if photo else 60 + 1.1 * frames), ("join", 5 if photo else 5 + 0.25 * frames)]
        out += [("fit", 30)] if photo and q != "preview" else []
    return out + [("save", 8 if photo else 5 + 0.03 * frames)]


def seconds(engine: str, kind: str, choices: dict, frames: int = 1) -> float:
    return sum(s for _, s in stages(engine, kind, choices, frames))


def spoken(secs: float) -> str:
    """"about 40 s", "about 3 min", "about 1 h 20 min"."""
    if secs < 55:
        return f"about {max(5, round(secs / 5) * 5)} s"
    m = secs / 60
    if m < 5:
        return f"about {round(m * 2) / 2:g} min"
    m = round(m) if m < 20 else round(m / 5) * 5
    return f"about {m} min" if m < 60 else f"about {m // 60} h" + (f" {m % 60} min" if m % 60 else "")


def took(secs) -> str:
    """How long a job really took: "48 s", "12 min 5 s", "1 h 3 min"."""
    if not isinstance(secs, (int, float)):
        return "time unknown"
    m, s = divmod(round(secs), 60)
    return f"{s} s" if not m else f"{m} min {s} s" if m < 60 else f"{m // 60} h {m % 60} min"


# --------------------------------------------------------------------------------------------- the words

HELP = {
    "coverage": {
        "front": "What the camera saw, with real depth. You see it in stereo and can move your head; behind things there "
                 "is nothing. Works with any photo or video, and is the fastest and most faithful.",
        "half": "The person from their front and both sides. An AI draws the sides that were not filmed, all at once "
                "and from known cameras, and the splats are learned from those views and the original.",
        "full": "The person from every side, back included. The back is imagined by an AI: it is plausible, not real. "
                "Photos of objects and animals work too.",
    },
    "subject": {
        "auto": "A person if there is one; if not, and it is a photo, the main object or animal.",
        "person": "One person: the largest and most central. Head and shoulders must be visible.",
        "object": "The main object or animal of a photo. It always comes out whole, from all sides.",
    },
    "background": {
        "none": "Only the person or object, with nothing around: the cleanest to walk around.",
        "scene": "They stand in their scene, which is made as in Front. What they hide of it is only a soft filling.",
    },
}


ONLY_PEOPLE = "In a video only people can be seen from the sides and from behind. For anything else, choose Front."


def possible(kind: str, choices: dict) -> bool:
    c = clean(choices)
    return kind == "photo" or c["coverage"] == "front" or c["subject"] != "object"


def lines(choices: dict, kinds: tuple = ("photo", "video"), frames: int | None = None) -> list[tuple[str, str]]:
    """What the choices do with each kind of file: (what file, text), for the window."""
    c, out = clean(choices), []
    for kind in kinds:
        if not possible(kind, c):
            out.append((kind.capitalize(), ONLY_PEOPLE))
            continue
        todo = engines(kind, c["coverage"], c["subject"])
        for engine in todo:
            name = kind.capitalize()
            if len(todo) > 1:
                name += " of a person" if engine == "person" else " of something else"
            out.append((name, about(kind, c, engine, frames if kind == "video" else 1)))
    return out


def times(choices: dict, kinds: tuple = ("photo", "video"), frames: int | None = None) -> str:
    """"photo about 20 min, video about 25 min": how long each kind of file takes."""
    c, out = clean(choices), []
    for kind in (k for k in kinds if possible(k, c)):
        engine = engines(kind, c["coverage"], c["subject"])[0]
        if kind == "video" and engine == "front" and not frames:
            out.append(f"video {FRONT_VIDEO[c['quality']]['per_frame']:g} s per frame")
        else:
            out.append(f"{kind} {spoken(seconds(engine, kind, c, 1 if kind == 'photo' else frames or LONGEST))}")
    return ", ".join(out)


def about(kind: str, choices: dict, engine: str | None = None, frames: int | None = None) -> str:
    """What will be done, in one or two sentences, with its time. ``frames``: of the clip, None when not known yet."""
    c = clean(choices)
    engine = engine or engines(kind, c["coverage"], c["subject"])[0]
    q, n = c["quality"], frames or LONGEST
    if engine == "front":
        if kind == "photo":
            p = FRONT_PHOTO[q]
            text = f"Up to {p['budget'] / 1e6:g} million splats with the photo's real depth"
            text += ", then corrected until they match the photo." if p["fit"] else "."
        else:
            p = FRONT_VIDEO[q]
            text = f"About {round(splats_per_frame(p['grid']), -4):,} splats in every frame, at {p['per_frame']:g} s per frame."
            if not frames:
                return text + " Times are estimates for an RTX 4080."
    elif engine == "object":
        p = OBJECT[q]
        text = f"{p['splats']:,} splats of the whole object, placed where the photo saw it."
        text += f" It is imagined {p['tries']} times, and the one that looks most like the photo stays." if p["tries"] > 1 else ""
    else:
        v = VIEWS[c["coverage"], q]
        text = f"{view_count(v)} views around the person, then about {LEARN[kind][q]['splats']:,} splats learned from them and the {'photo' if kind == 'photo' else 'video'}."
        if kind == "video":
            text += " At most 4 to 5 seconds of video."
    return f"{text} Takes {spoken(seconds(engine, kind, c, 1 if kind == 'photo' else n))} on an RTX 4080 (an estimate)."
