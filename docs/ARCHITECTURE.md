# Architecture (2D2VR 3.0)

```text
   GUI (PySide6)            CLI
   Create · Results · 3D viewer · Components · Settings · Diagnostics
        │                    │
        └────────┬───────────┘
                 ▼
     four choices (plans.py): coverage · subject · background · quality
                 ▼
     job runner (jobs.py) ── run_report.json for every job
     ingest → select the engine → make → validate → export (+ README.txt)
                 │
   ┌─────────────┼──────────────────────────────┐
   ▼             ▼                              ▼
 Front          Person (180°, 360°)            Object (360°, photos)          one adapter each: backends/
 any photo      a photo, or 4-5 s of video     an object or an animal
 or video
   │             │                              │
 front_worker   body_worker    who, body,      object_worker  cut out, imagined
   │                           lens, cameras      │           whole, placed where
   │            views_worker   6-48 views,        │           the photo saw it
   │                           all together       │
   │            train_worker   splats that        │
   │             │             learn from them    │
   │             └──── scene, if kept: front_worker without the subject → join_worker ────┘
   ▼             ▼                              ▼
 photos: fit_worker (the splats corrected against the photo's own pixels)
   ▼
 scene.ply / scene.splat (photos)          scene.splv (videos; + the first frame as .ply / .splat)
   │                                         │
   └──────────────┬──────────────────────────┘
                  ▼
   App 3D viewer (gui/viewer.py, gl_view.py)       Browser VR player (assets/webxr/player.*)
   OpenGL point sprites; .splv: decoder thread,     served on 127.0.0.1 (vr_server.py, HTTP range);
   sound (QtMultimedia) as the clock                WebGL2 splat rasteriser, decode worker pool,
                                                    sort worker, <audio> as the clock, WebXR
```

Why these methods and not others: `docs/research/v3-angles-and-splats.md`.

## Design rules

- **The app never imports research code.** Each step is a script of `workers/` that runs in its own process inside an isolated
  runtime, and talks JSON lines on stdout (`workers/_protocol.py`):
  - `photo-cu128` (PyTorch 2.8, CUDA 12.8): every network;
  - `render-cu124` (PyTorch 2.4, CUDA 12.4): gsplat with its ready-built kernels: learning, the fit, the views sheet.
- **One network at a time holds memory**: when a process ends, everything it took is free. Cancelling kills the whole tree.
- **Out of memory is expected.** `Run.worker(stage, request, lighter=[…])` tries a step again with less, and the report says so.
  Splat videos go on from the last finished frame. The fit to the photo never makes a job fail.
- **Every splat says where it comes from**: *inferred* (the picture shows it, its depth is predicted), *generative* (an AI imagined it),
  *unknown* (it continues what is next to it: the strip behind silhouettes, the scene behind a subject). `coverage` in the report counts
  them. Nothing is called *observed*: that would need several real cameras.
- **Fail honestly.** An engine that cannot run says why. When too few of the drawn views show the person as they are, the job stops with
  that message instead of making a bad splat. A photo without people goes to the engine for objects when the subject is automatic.
- **Memory is bounded**: frames are written to disk as they are made, files are assembled by streaming, and both players decode a few
  seconds ahead at most.

## The engines

### Front (`front_worker.py`, `front_geometry.py`, `infinisplat_net.py`)

1. MoGe-3 (`metric_depth.py`): metres and lens. Photos: the picture, its mirror image and a coarser pass, median in log depth; the EXIF
   lens is checked against what the network sees.
2. Sapiens2 (`human_geometry.py`): the relief of the people, joined inside their outline, and a second opinion on the size.
3. InfiniSplat's depth network, prompted with that depth, asked at every point of the grid; its answer is tied to the prompt.
4. InfiniSplat's Gaussian head: size, turn, colour, opacity of each point. Points between a silhouette and what is behind are dropped;
   a strip behind the silhouettes continues the background.
5. Photos: `fit_worker.py`.

A video is cut into shots (`media.find_cuts`). Each one keeps one lens, one scale and one nearest point, and its splats sit at fixed points
of the picture. The depth is steadied with optical flow (a global and a local correction, and a hold where nothing changes).

### Person (`body_worker.py` → `views_worker.py` → `train_worker.py`)

1. **Body** (`body_world.py`, `human_body.py`, `matte.py`): Sapiens2 finds the person, BiRefNet cuts them out, SAM 3D Body measures
   skeleton and skin in every frame. Movement steadied; the vertical from floor and walls; cameras placed around.
2. **Views** (`views_net.py`): 4DAnyone in groups of six, 121 frames (33 for a photo's Preview); with more than one group, a first round of
   six reference views. What fits of its blocks stays on the card, the rest waits in RAM. Every view is cut out and compared with the
   skeleton that it had to follow; those that do not match are not used.
3. **Learn** (`train_person.py`, `hull.py`, `body_motion.py`, `gs_render.py`): a solid carved from the outlines, with the relief that
   Sapiens2 sees aligned to it, gives the first splats. They learn with gsplat from the views, and in half of the steps from the original
   at full resolution. Corrections of each view's colours, camera and details (a net of slips) absorb small disagreements. Videos: one
   set of splats, carried by about 1,200 handles on the skin.

### Object (`object_worker.py`, `idol.py`)

BiRefNet cuts it out, Idol imagines it (three times in Maximum), and `Pose` finds from where the photo saw it by drawing it from all
around and refining the best places; the closest try stays. MoGe-3 gives its distance and size.

### The scene around a subject (`without.py`, `join_worker.py`)

The front engine runs with the subject taken out: what they hid is filled softly from what is around (in a video, also with what other
frames show). `join_worker.py` puts the subject in, at the measured size and place.

## The splat video format (.splv)

Defined in `workers/splv_codec.py` (numpy + zlib only, shared by the workers and the app; the browser player
decodes the same layout):

- `b"SPLV"`, version, a JSON header (fps, frames, splats per frame, quantization ranges, the filming camera,
  the vertical and the starting place if they were measured, the frame index with keyframe flags, the audio track), then the data.
- Every frame has the same K splats in the same order: in Front a fixed grid of points of the picture, for a person
  the same splats carried by the body. So an order sorted for one frame is valid for the next, and still parts of the
  scene are identical across frames.
- 17 bytes per splat before compression:
  - position as image-plane u, v and log depth (16 bits each);
  - log size relative to the depth (3 × 8 bits);
  - rotation quaternion (4 × 8 bits);
  - colour and opacity (4 × 8 bits).
- Per field and frame the encoder picks a filter (difference to the previous frame and/or to the previous
  splat), splits 16-bit values into byte planes, and deflates. Keyframes, about one a second and at every cut, allow seeking.
- The sound is stored whole (Opus in WebM, else AAC) after the frames.

## The ideal view (VR player)

- `vr_server.subject_distance`: the 30th percentile of depth of the splats in the central half of the picture;
  passed to the player as `subj` with the levelling transform (`q`, `p`) and the orbit target (`t`).
- `player.js idealEye()`: the camera's place (the origin of the levelled scene), stepped back along its axis
  when the subject is nearer than 0.9 m at the current size.
- Level is found in the splats (`align.estimate_up`: floors and walls). A subject alone has neither, so its engine hands over what it
  measured: `up` in the scene's metadata or the .splv header, and a first camera (`cameras[0]`, `start`) that looks straight at the
  subject from as far as the picture was taken, at most 10° above or below a person and level with an object. The picture's own camera is
  always the last one.
- `recenter(head, forward)`: puts that eye at the head's current position in the `local` reference space and
  turns the scene so the camera's heading is where the head looks (level). It runs on entering VR and on any
  thumbstick click; the A/B size is kept (A + B resets it).

## Real-world scale

- MoGe-3 gives metres. With people in the picture, their size (Sapiens2, SAM 3D Body) corrects it.
- In a splat video the scale is measured once for each shot.
- In VR, A/X and B/Y scale the whole scene about the camera's place, to correct what is still off.

## Files

| Module | Role |
|---|---|
| `plans.py` | the four choices, what each means for the engines, times, and the texts of the window |
| `jobs.py` | the job pipeline and its report |
| `selector.py` | which engine for a file and its options, and why not when none can run |
| `backends/engine.py` | what the engines share: a run of workers, retries with less, saving |
| `backends/front.py`, `person.py`, `object.py` | the three engines |
| `backends/sheet.py`, `workers/render_worker.py` | `views_sheet.png` |
| `workers/` | the steps above; `tensor_file.py` reads weights without mapping them, `pictures.py` and `splat_io.py` read and write |
| `splv.py`, `workers/splv_codec.py` | the splat video format |
| `vr_server.py`, `assets/webxr/player.*` | the browser VR player |
| `gui/viewer.py`, `gui/gl_view.py` | the app's 3D viewer |
| `models.py`, `runtimes.py`, `components.py` | downloads, verification, the Components page |
| `media.py` | FFmpeg: probing, frames, cuts, sound, EXIF lens |

## Tests

| Folder | What it checks | Runs |
|---|---|---|
| `tests/unit`, `tests/integration` | the app, with stand-in workers; the player in headless Chromium | Linux and Windows CI |
| `tests/engines` | the workers on the CPU: networks with small random weights, names and shapes against the published files, geometry on synthetic scenes | Linux CI with the exact versions of the app; Windows inside the installed runtimes (`integration`) |
| the same, on an imaginary card (`imaginary_card.py`) | the branches that only a graphics card takes: 16 bits, autocast, and that nothing on the card meets something in RAM. Nothing about speed, memory or CUDA's own kernels | Linux CI (`engine_tests.py --card`, PyTorch 2.10) |
| `tests/upstream` | rewritten networks, and the reserve renderer of splats, against the original code, number by number | by hand, with clones of the originals |
