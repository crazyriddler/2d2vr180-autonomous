# Execution plan and status

Legend: ✅ done and tested here · 🟡 made and tested with stand-ins, not yet with the real models on the RTX 4080 · ⬜ not started

## 3.0 — photo and video from zero (2026-12-26)

- ✅ Research of the methods of late 2026 and why these were chosen (`docs/research/v3-angles-and-splats.md`)
- ✅ Four choices (coverage, subject, background, quality) in `plans.py`, with the time and memory each needs; new Create page
- 🟡 **Front** engine: InfiniSplat's network (rewritten; checked against the original code) fed with MoGe-3's measured depth, people's shape
  from Sapiens2, and for photos a fit against the picture; in video the depth is held steady within each shot
- 🟡 **Person** engine: SAM 3D Body and MoGe-3 set the stage and the cameras; 4DAnyone draws the views in 16 GB; bad views are left out; the
  splats are learned in 3D (photo) or carried by the body (video), and tied to the full-resolution picture. A photo is given to 4DAnyone as
  a still clip: our own use of it, which nobody has published results of
- 🟡 **Object** engine: Idol, with the camera of the photo found by drawing, then the fit
- 🟡 The scene behind a 180°/360° subject: what the subject hid is filled softly and marked as unknown
- ✅ Every splat says whether the picture shows it or an AI imagined it; the report adds it up
- ✅ A subject alone starts upright, straight ahead and at its distance in the viewer and in VR (the engines hand over the vertical they
  measured; without a floor the viewer cannot find it)
- ✅ Old engines, their models and options removed; downloads of older versions can be deleted from Components
- ✅ Both runtimes installed on a clean Windows by CI, and the engines' tests run inside them (no model weights, no graphics card)
- ✅ The main engine that 2.0.0-rc10 installed is updated in place by CI: about 0.1 GB, PyTorch stays; the app says so and calls it an update
- ✅ The engines' tests also run on an imaginary card (`tests/engines/imaginary_card.py`): the branches in 16 bits, and no mixing of what is on
  the card with what is in RAM
- 🟡 Views that disagree are straightened while the splats learn (`Trainer.slipped`); how much 4DAnyone's really do will be in the reports of
  the owner's jobs (`views_off_px`)
- ✅ 3.0.0-rc1 published as a pre-release by run 51909509716 (every job green, the clean Windows and the update from 2.0 included); the ZIP
  was downloaded and compared with the repository
- ⬜ Owner's tests on the RTX 4080 and the headset

## 2.0 — the reform (2026-10-14): Real 3D photos and splat videos, VR180 removed

- ✅ Rename 2D2VR180 → 2D2VR (package `twod2vr`, data folder migrated on first start, installer replaces 1.x)
- ✅ Removed: VR180 renderer and outputs, 4D video (video4d, scene4d, .splatv), multi-view, Quick 3D, rc54/rc55 Real 3D
  methods, three.js viewer; models VGGT, MoGe-2, Depth Anything, Wan 2.2, LaMa, angles LoRA; runtime recon3d-cu124
- ✅ Components: only what Real 3D uses, all recommended; old downloads listed with a delete button
- 🟡 `splat_video` backend + `workers/video_splat_worker.py`: Real 3D per frame (MoGe-3, Sapiens2, eye scale, SHARP with
  depth), one lens and scale per clip, depth stabilisation, frames written as they are made, OOM → resume with lighter settings. Exercised with
  stand-in models; real models not yet run on the RTX 4080
- ✅ `.splv` format (`workers/splv_codec.py`): fixed splat subset, 17 B/splat quantized, per-field temporal/spatial
  filters, byte planes, deflate, keyframes, Opus sound
- ✅ Browser player (`assets/webxr/player.*`): .splat and .splv, range streaming, decode worker pool, sound as the clock,
  WebXR size buttons (A/X, B/Y, stick click), trigger play/pause — headless Chromium tests
- ✅ App viewer plays .splv with sound (QtMultimedia) and a timeline; decoder thread; GL and CPU paths tested
- ✅ Owner test on the RTX 4080 + headset (rc2-rc5: photos and splat videos work; video depth, photo relief and the
  AI fill improved after the owner's reports)
- 🟡 rc6: maximum detail for photos (patch-fused depth, whole-scene placement, SHARP on parts)
- 🟡 rc7: precision for photos (`workers/precision.py`, `workers/refine.py`): lens check, MoGe-3 passes, Depth Pro
  joined, normals → fine relief (MoGe-3, Sapiens2 normals), clean depth edges, every splat placed, fit to the photo,
  MoGe-3 Giant, 3 x 3 parts for 24 MP photos. Stand-in tests and the real workers end to end with stand-in models;
  run on the RTX 4080 (owner, rc7): works, but the renderer, one face's scale and the detail fusion needed rc8
- 🟡 rc8: renderer runtime `render-cu124` (prebuilt gsplat; in photo-cu128 gsplat needed a CUDA toolkit and never ran,
  so the AI fill was always skipped); eye-distance outliers left out; patch fusion without the affine shift

- 🟡 rc9: AI fill removed (owner: not good enough for its ~36 GB), Qwen models and painter engine dropped; photo quality
  modes as plans (`backends/locked.PHOTO_PLANS`): Fast / Auto / Quality differ in depth models, normals, fit and detail

- 🟡 rc10: video modes balanced (clean edges + every splat placed in all, MoGe-3 size and steps by mode, normals relief
  in Quality); VR ideal view (camera place, level, comfortable distance) at the start and on either stick click,
  from the current head pose; size kept, A+B resets it

## Earlier (1.x)


## Milestone 1 — diagnostics, skeleton, job system
- ✅ `twod2vr180.hardware` (nvidia-smi probe, RAM, disk, FFmpeg) + `2d2vr180-cli doctor`
- ✅ `tools/diagnostics/gpu_smoke_test.py` (runs inside a runtime) — 🟡 not run on a GPU
- ✅ Job system (`jobs.py`): stages, progress events, cancellation (kills worker tree), `run_report.json` for every outcome
- ✅ Backend contract (`backends/base.py`): prepare / can_run / estimate / run / export / cleanup + availability reasons
- ✅ Worker protocol (`workers/_protocol.py`), isolated runtimes via bundled `uv` (`runtimes.py`)

## Milestone 2 — photo backend
- 🟡 `moge_rgbd`: MoGe-2 point map → surface-aligned Gaussians + textured OBJ (conversion tested; model never run)
- 🟡 `sharp`: Apple SHARP adapter (research profile only)
- 🟡 Real 3D v3 (rc56, default): the photo locked — SHARP aligned to MoGe-3 metric depth at the real lens,
  eye-distance scale check, A/B export + views sheet (`backends/locked.py`, `workers/sharp_depth_worker.py`).
  rc57: holes of moved views (what the photo never saw) painted by Qwen/LaMa, depth tied to the scene,
  SHARP with composite depth, only hole splats added (`fusion.unseen_by_photo`, `fusion.add_fills`).
- 🟡 rc58: scale always calibrated to the eye distance (setting, default 63 mm; human-model fallback); people's
  3D shape from Sapiens2 pointmap + seg fused into MoGe depth (`workers/human_geometry.py`, vendored backbone)
- 🟡 Real 3D AI views joined (rc55, now an option): 3 Qwen views (one attempt each) + SHARP on the photo and each view, joined by
  `fusion.py` (VGGT poses or requested orbit, coloured ICP, photo-first dedup, rubber-sheet filter, colour gain).
  Fusion unit-tested on synthetic scenes; job path tested with fake workers; not yet run on the RTX 4080

## Milestone 3 — video (rebuilt on 4D in rc49)
- ✅ Video analysis: fixed vs moving camera (phase correlation), moving subjects, scene cuts, best frame
- ✅ 4D scene model (`scene4d.py`): background + time-local / moving splats, `.splatv` read/write (splaTV layout)
- ✅ 4D players: WebXR/desktop `player4d` (browser test, SwiftShader) and the app viewer's timeline (offscreen + Xvfb GL)
- 🟡 `video4d` worker: VGGT poses for every frame, MoGe-2 aligned depth, moving masks by 3D reprojection (unit-tested on
  synthetic scenes), masked background training, per-frame moving splats — dry-run end to end with mocked models;
  never run with the real models / GPU
- 🟡 VR180 video from the 4D scene (GPU renderer draws the splats of each frame's time); old per-frame and
  camera-path VR180 code removed
- 🟡 Moving parts as moving Gaussians (rc50, Spacetime-Gaussian optimisation seeded by group following; CPU-tested on
  synthetic motion), continuous playback and 24 fps VR180
- ⬜ Real volume for moving subjects (Shape of Motion-style motion bases + 2D tracks)

## Milestone 4 — viewer / export
- ✅ PLY (INRIA 3DGS layout) + `.splat` + OBJ/MTL/texture; provenance sidecar; SHARP-style PLY import
- ✅ Interactive viewer (orbit/pan/zoom, provenance colouring) in the PySide6 GUI

## Milestone 5 — VR180
- ✅ Stereo from the 3D scene (never pixel shifting): parallel eyes, half-equirect VR180 and flat 3D, SBS/TB
- ✅ Coverage masks, content-FOV measurement, `is_full_vr180` + honesty note
- ✅ H.264/yuv420p MP4 encode with `_180_LR`/`_180_TB` naming and Spherical Video V2 `st3d`/`sv3d` metadata (VR180 equi bounds), verified by FFmpeg

## Milestone 6 — model manager
- ✅ Manifest, license acceptance, resumable `.part` downloads, SHA256 pin or TOFU, verify, delete, disk check
- ⛔ Model SHA256/size/revision values (Hugging Face unreachable from sandbox)

## Milestone 7 — installer
- ✅ PyInstaller spec (GUI + CLI exes, bundled ffmpeg/uv), Inno Setup per-user installer, portable ZIP, checksums, release manifest
- ✅ Windows CI (`.github/workflows/build.yml`): tests, PyInstaller build, frozen acceptance, installer + ZIP, silent install / run without Python / uninstall
- ⬜ Clean Windows 11 VM install test with interactive GUI launch

## Milestones 8–9 — generative repair, specialists
- ⛔ GSFixer / GSFix3D / One2Scene evaluated and registered as unsupported with reasons (licence / toolchain / VRAM)
