# Master plan

Where the project goes. What is done and what is not: [status/EXECUTION_PLAN.md](status/EXECUTION_PLAN.md). Why these methods and not
others: [research/v3-angles-and-splats.md](research/v3-angles-and-splats.md).

## 3.0 — photo and video from zero (December 2026)

The owner asked for both modes to be made again from nothing, with the choice of how much is reconstructed: seen from the front only,
half a turn, or all around. What stays: the application, its viewer and the VR player.

1. **Front**, for anything: each pixel becomes splats at a depth that was measured, not guessed by the splat network.
2. **A person, 180° or 360°**: a model draws what synchronized cameras around them would have seen, from places that are known beforehand;
   the splats are learned from those views and tied to the original picture. For video too, 4-5 seconds at a time.
3. **An object or animal, 360°**: a 3D model imagined from the photo, put where the photo was taken from, and corrected against it.
4. Everything within 16 GB of graphics memory and 32 GB of RAM, one network at a time, with a lighter retry when memory runs out.

### Next, in this order

1. The owner's tests on the RTX 4080: the times, the memory and, above all, how it looks. Nothing of 3.0 has run there yet.
2. Tune with those results: the weight of the drawn views against the photo, the number of splats, the steps of each quality.
3. Ideas to consider if they are worth it:
   - a cheap "front arc" for people (6 views at ±30°, about 4 minutes), between Front and 180°;
   - at Maximum, a second set of views close to the head and upper body;
   - people longer than 121 frames, in overlapping pieces.

### Watch

General scenes from other angles need models that do not fit this computer today (see the research). Look again when one does.

---

# The first plan (1.0, September 2026)

Kept as history: the phases that built the application. Its photo and video backends were replaced in 2.0 and again in 3.0, and VR180
(phase 7) was dropped in 2.0.

## Phase 0 — Repository reconnaissance

Goal: establish the real current state of every candidate project.

Candidates:

- https://github.com/jaskirat1616/Splatline
- https://github.com/jashshah999/recon3d
- https://github.com/facebookresearch/vggt
- https://github.com/Wang-pengfei/One2Scene
- https://github.com/apple/ml-sharp
- https://github.com/NVlabs/LongSplat
- https://github.com/DongLiangSXU/DepthSplat
- https://github.com/GVCLab/GSFixer
- https://github.com/GSFix3D/GSFix3D
- https://github.com/nerfstudio-project/gsplat

The exact URLs must be verified by the agent before use. Do not assume a repository still exists under the same owner/path.

Deliverable:
`config/upstream-lock.json` containing exact resolved commits, licenses, model licenses, build notes and status.

## Phase 1 — Prove the local hardware path

Create `tools/diagnostics` that reports:
- Windows version;
- NVIDIA driver;
- CUDA runtime visible to PyTorch/backend;
- RTX model;
- total/free VRAM;
- CPU/RAM;
- disk space;
- FFmpeg availability.

Create a minimal GPU smoke test.

Target: RTX 4080 16 GB.

## Phase 2 — Backend adapters

Implement a common interface:

`Backend.prepare()`
`Backend.can_run(input, hardware)`
`Backend.estimate(input, hardware)`
`Backend.run(input, options, progress_callback)`
`Backend.export(result, destination)`
`Backend.cleanup()`

Each backend runs in its own isolated environment/runtime where required.

## Phase 3 — Photo pipeline

First production candidate:
- SHARP or another verified single-image feed-forward 3DGS backend if license permits the user's intended use.
- Alternative open backend if licensing or Windows compatibility blocks SHARP.

Second candidate:
- One2Scene for explorable single-image scenes.

The agent must benchmark:
- fidelity to source;
- camera-motion stability;
- VRAM;
- runtime;
- output quality.

## Phase 4 — Video pipeline

First production candidate:
- recon3d as integration reference;
- VGGT for camera/depth;
- gsplat for splatting.

Then evaluate:
- LongSplat;
- DepthSplat;
- factor-graph refinement.

Important: a camera-fixed video is a special case. If the scene is static, many frames are redundant. If people/animals move, temporal processing can help observe changing surfaces but may violate static-scene assumptions. The pipeline selector must distinguish these cases where practical.

## Phase 5 — Human/animal/object specialization

Do not force one reconstruction algorithm to handle everything.

Implement capability tags:
- `scene_static`
- `object_centric`
- `human`
- `animal`
- `dynamic`
- `single_view`
- `multi_view`
- `novel_view_completion`

Add specialist backends only after license and local-hardware validation.

## Phase 6 — Novel-view completion

Candidate:
- GSFixer
- GSFix3D
- One2Scene's novel-view generator
- other validated 2026 projects discovered during reconnaissance

This is experimental until:
- it preserves source-view identity;
- does not visibly change observed pixels without permission;
- produces temporally stable output;
- runs within RTX 4080 constraints or has a documented fallback.

## Phase 7 — VR180

Do not convert a 2D frame to SBS merely by shifting pixels.

Preferred pipeline:

3D representation
→ virtual left/right cameras
→ render
→ repair missing/disoccluded areas
→ equirectangular/hemispherical projection
→ SBS/TB encode.

The first supported VR180 mode may use a constrained field of view if full hemispherical completion is not reliable. The UI must report the actual FOV and generated coverage.

## Phase 8 — Desktop application

Recommended architecture:
- Python backend is allowed internally.
- GUI should be a compiled desktop shell.
- IPC between GUI and worker process.
- worker process owns ML runtime.
- FFmpeg handles media I/O.
- job queue with cancel/resume.
- logs and progress.

Candidate GUI technologies:
- PySide6 packaged with PyInstaller/Nuitka;
- Tauri/Electron only if they materially simplify packaging.

Do not choose a technology based on fashion. Benchmark build size, startup time, GPU process management and installer reliability.

## Phase 9 — Runtime/model manager

Models are downloaded on demand.

Every model entry needs:
- name;
- URL;
- source;
- exact revision;
- license;
- SHA256;
- size;
- required VRAM;
- supported backends;
- redistribution permission;
- local path.

Downloads must be resumable and atomic:
`.part` → verify → rename.

## Phase 10 — Packaging

Produce:
- portable ZIP;
- installer EXE;
- optional offline runtime bundle where licensing allows.

Do not bundle restricted weights.

For every release:
- `checksums.sha256`
- `release-manifest.json`
- human-readable release notes
- hardware support matrix.

## Phase 11 — Acceptance

Mandatory test inputs:
- simple indoor scene;
- object;
- human;
- animal if an openly licensed test asset is available;
- static camera video;
- moving-subject fixed-camera video.

Tests must include:
- launch;
- model download;
- inference;
- cancellation;
- low-disk handling;
- insufficient VRAM handling;
- missing model handling;
- output validation;
- corrupted input handling.

## Phase 12 — Release

Only after acceptance:
- tag `vX.Y.Z`;
- build release assets;
- upload to GitHub Release;
- generate release notes;
- attach checksums;
- record exact upstream commits.

## Long-term roadmap

V1:
- reliable photo/video → 3DGS;
- viewer;
- OBJ;
- basic VR180.

V2:
- One2Scene/single-image exploration;
- better novel-view completion;
- improved fixed-camera video.

V3:
- specialist human/animal pipelines;
- stronger temporal consistency;
- quality presets;
- automated backend selection.
