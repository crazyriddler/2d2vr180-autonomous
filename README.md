# 2D2VR

A Windows desktop application that turns, on your own NVIDIA GPU (target: RTX 4080 16 GB), **photos into 3D Gaussian splats** and **videos
into splat videos** (`.splv`, with their sound), to look at in the app's 3D viewer and in VR (WebXR). You choose from where:

| | What you get | Works with |
|---|---|---|
| **Front** | what the camera saw, with real depth | any photo or video |
| **180°** | a person, from their front and both sides | photos, and 4-5 s of video, of one person |
| **360°** | a person, back included; or a whole object or animal | the same, and photos of objects and animals |

What the camera did not see is imagined by an AI, and every splat carries that mark. Nothing you process leaves the computer. The end user
never installs Python, CUDA, Git or anything else: the app downloads its engines and models once, with their licences shown first.

3.0 makes photo and video from zero with the methods of late 2026: why these and not others, in
`docs/research/v3-angles-and-splats.md`; how to use it, in `docs/USER_GUIDE.md`; what is new, in `docs/RELEASE_NOTES.md`.

## Quick start (source checkout)

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src python -m twod2vr.cli doctor          # GPU / driver / FFmpeg diagnostics
PYTHONPATH=src python -m twod2vr.cli backends        # what can run here, and why not
PYTHONPATH=src python -m twod2vr.cli runtimes install photo-cu128
PYTHONPATH=src python -m twod2vr.cli models download moge-3-vitl --accept-license
PYTHONPATH=src python -m twod2vr.cli models download infinisplat --accept-license
PYTHONPATH=src python -m twod2vr.cli run photo.jpg   # -> jobs/<id>/export + run_report.json
PYTHONPATH=src python -m twod2vr.cli run clip.mp4    # -> jobs/<id>/export/scene.splv
PYTHONPATH=src python -m twod2vr.cli view-vr jobs/<id>/export/scene.splv
PYTHONPATH=src python -m twod2vr.cli gui
```

Build instructions: `docs/BUILDING.md`. Architecture: `docs/ARCHITECTURE.md`.

## Layout

| Path | Content |
|---|---|
| `src/twod2vr/` | application: hardware probe, media, job system, selector, scene I/O, splat video I/O, model & runtime managers, VR player server, CLI, GUI |
| `src/twod2vr/plans.py` | the four choices (coverage, subject, background, quality), what each means and how long it takes |
| `src/twod2vr/backends/` | the three engines: `front`, `person`, `object` |
| `workers/` | scripts executed inside the isolated GPU runtimes (JSON-lines protocol); `splv_codec.py` is the splat video format |
| `assets/webxr/` | the browser player (`player.html`, `player.js`) for `.splat` and `.splv` |
| `config/` | upstream commit lock, model manifest, runtime manifest, bundled-tool lock |
| `packaging/` | PyInstaller spec, Inno Setup installer |
| `scripts/` | bootstrap/build/test/package/release scripts and helpers |
| `tests/` | the app with stand-in workers and the player in headless Chromium; `tests/engines`: the workers on the CPU with small random networks; `tests/upstream`: rewritten networks against the originals |

## Rules for contributors (and Claude Code)

- Do not commit model weights or runtimes; do not vendor third-party repositories without a licence note.
- Never present AI-generated geometry as observed: every splat carries its provenance.
- Do not declare a pipeline ready without its tests; record exact upstream commits.
- No secrets in source, logs or artifacts.

See `CLAUDE.md`, `docs/PLAN.md`, `docs/ARCHITECTURE.md` and `.claude/skills/`.
