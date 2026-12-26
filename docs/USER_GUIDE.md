# 2D2VR — User guide

2D2VR turns **photos into 3D Gaussian splats** and **videos into splat videos** that you look at in VR.
You choose how far you want to walk around them: from the **front**, from **180°** or from **360°**.
Everything runs on your own computer: nothing you process is uploaded anywhere.

## Requirements

- Windows 10 (build 19041+) or Windows 11, 64-bit
- An NVIDIA graphics card, made for an RTX 4080 (16 GB). Front and objects need 8 GB, people from the sides need 16 GB.
  Driver 570 or newer.
- 32 GB of RAM for people from the sides; 16 GB is enough for the rest
- About 50 GB of free disk space for everything, or 10 GB for Front only (without its optional parts), plus space for your
  results (a splat video takes 5-12 GB per minute)
- Internet access **only** for the one-time download of the engines and models

You do **not** need Python, CUDA, Git, Conda, Visual Studio or anything else.

## Install

1. Download `2D2VR-<version>-setup.exe` from the GitHub release (or the portable ZIP).
2. Run it. It installs for your user only; no administrator rights are needed.
   - It replaces older versions. Your results and the models that are still used are kept.
3. Start **2D2VR** from the Start menu.

## First start: install the components

Two ways:
- **Create page**: choose what you want to make. A line at the top says what it needs and how big it is; **Install** gets just that.
- **Components page**: **Install everything**.

| Component | For | Size |
|---|---|---|
| Main engine | everything | 5.5 GB |
| Splat trainer | people; optional for the rest (it corrects the colours against the photo) | 3 GB |
| MoGe-3 Large: distances in metres and the lens | everything | 1.5 GB |
| MoGe-3 Giant: the same, more accurate | optional: photos in Standard and Maximum | 5 GB |
| InfiniSplat: fine relief and splats | Front, and keeping the scene around a person or object | 2.7 GB |
| Sapiens2 body parts: where the people are | people; optional for Front | 1.6 GB |
| Sapiens2 3D shape: faces, folds and hands | optional: Front and people. Recommended if there are people | 6.5 GB |
| BiRefNet: cut-outs | people and objects | 0.4 GB |
| SAM 3D Body: the body | people | 2.8 GB |
| 4DAnyone: the person from all around | people | 15.5 GB |
| Idol: whole objects and animals | objects | 4.7 GB |

Every model shows its licence before it is downloaded. Downloads go on where they stopped if they are interrupted, and are verified
(SHA256) before use.

**Models of older versions** (SHARP, Depth Pro, the surface normals of Sapiens2, YuNet… about 11 GB from 2.0) are not used any more: the
Components page lists them with a **Delete them** button.

## What do you want to see?

Drop photos or videos on the **Create** page (or click to browse) and choose:

| | What you get | Works with |
|---|---|---|
| **Front** | What the camera saw, with real depth and volume. You see it in stereo and can move your head; behind things there is nothing. The fastest and the most faithful | any photo or video |
| **180°** | A person, from their front and both sides | photos, and 4 to 5 seconds of video, of one person |
| **360°** | A person, back included; or a whole object or animal | the same, and photos of objects and animals |

What the camera did not see **is imagined by an AI**. It is plausible, not real: the back of a jacket will be *a* back that fits.

- **Of whom**. *Automatic*: a person if there is one; if not, the main object or animal of the photo.
  Objects always come out whole, also with 180°.
- **Around them**. *Only the subject*: with nothing around, the cleanest to walk around. *Keep the scene*: they stand in their scene,
  made as in Front; what they hid of it is only a soft filling.
- **Quality**, with its time on the page. Times on an RTX 4080 (**estimates**, not measured yet):

| | Preview | Standard | Maximum |
|---|---|---|---|
| Photo, Front | 35 s | 1.5 min | 3 min |
| Photo, person 180° | 5 min | 20 min | 35 min |
| Photo, person 360° | 8 min | 30 min | 50 min |
| Photo, object 360° | 1.5 min | 2.5 min | 5 min |
| Video, Front, 10 s at 30 frames per second | 5 min | 8 min | 12 min |
| Video, person 180°, 4 s | 13 min | 25 min | 40 min |
| Video, person 360°, 4 s | 20 min | 35 min | 55 min |

  Keeping the scene adds 1 to 5 minutes. **Start with Standard**: Maximum takes much longer for a smaller step.
- **Videos**. *Start at* and *Length* choose the part of the video. In Front you can also lower the *Frames per second*, which makes
  it faster and smaller. 180° and 360° always use the video's own rate and at most the next 121 frames (4 to 5 seconds): choose where
  they start.

Press **Generate**. Jobs run one after the other; the log shows every step.

### For good results from the sides

- **One person**, whole or from the hips up, well lit, not cut by the edge and not hidden by things. With several, the largest and most
  central one is used.
- In a video: one shot, without cuts. If the person turns, better: what the camera saw is always worth more than what is imagined.
- Look first at **`views.jpg`** in the result: the views as the AI drew them. Those with a red frame did not match the body and were not
  used.
- A photo of a person with *An object or animal* takes 2.5 minutes instead of 20 or 30. Good for a quick look or for figures and
  statues; the face and the clothes will be less faithful.

### How each one works

**Front.** MoGe-3 measures the picture in metres and finds its lens (the one written in the photo is checked against it). Sapiens2 gives
people their own relief. InfiniSplat draws the fine relief and the edges on that measurement and turns it into splats: up to 0.6, 1.5
or 3.5 million for a photo, and about 256,000, 502,000 or 655,000 in every frame of a video. A photo is then corrected against its own
pixels. A narrow strip goes on behind the silhouettes, so that moving your head opens no gaps. In a video the size, the lens and the
depth are kept steady from one frame to the next.

**A person.** The body is measured (skeleton and skin). 4DAnyone draws what 6 to 48 cameras around the person would have seen, **all at
once and from known places**, so that they agree with each other. Each view is checked against the body and the bad ones are thrown
away. Then the splats are laid on the measured surface and learn from those views and, above all, from your photo or video at its full
resolution; small disagreements between the views are straightened out, so that they do not blur the person. In a video the splats are
carried by the body.

**An object or animal.** It is cut out, Idol imagines it whole, and the place from which the photo saw it is found, so that it stands
where it was and at its size. In Maximum it is imagined three times, and the one that looks most like the photo stays.

## Results

**Results** lists every job. For each one:

- **Play / explore in 3D** opens it in the app's 3D viewer: drag to orbit, right-drag to pan, wheel to zoom.
  - A splat video plays with its sound; the timeline under the view seeks.
  - When a frame is not ready yet, playback waits instead of skipping, so the speed stays steady.
- **View in VR** opens it in the VR player (next section).
- **Open folder** shows the files; each result folder has a `README.txt` explaining them:

| File | What it is |
|---|---|
| `scene.splv` | the splat video, with the sound (videos) |
| `scene.ply` | the splat (photos) or the first frame (videos), standard 3DGS format |
| `scene.splat` | the same in the compact web format |
| `views_sheet.png`, `around.jpg` | the result seen from a few places, or from all around |
| `views.jpg` | the views of the person as the AI drew them (red frame: not used) |
| `body.jpg` | the body that was found: skin, skeleton and outline |
| `relief.png` | the measured depth, shaded: as measured, and as used |
| `../run_report.json` | every detail of the run: models, timings, what was seen and what was imagined, warnings |

## View in VR

The player opens in **Google Chrome** or **Microsoft Edge** on this PC. It is served only to this computer
(127.0.0.1); nothing is uploaded.

1. Connect your headset to the PC: **Quest Link** (cable), **Air Link**, **Virtual Desktop** or **SteamVR**.
2. Press **ENTER VR** in the page. You start at the **ideal view**:
   - where the camera stood (the only place where nothing is missing behind people and objects); a person or an object
     on its own is straight ahead and upright, as far from you as it was from the camera;
   - level, facing what it photographed or filmed, at your own eye height;
   - one step back if the subject is closer than 0.9 m, which is uncomfortable in a headset.
3. Controllers:

| Button | Action |
|---|---|
| **A** or **X** (hold) | make everything smaller |
| **B** or **Y** (hold) | make everything bigger |
| **Click either stick** (left or right) | back to the ideal view, from wherever you have walked or turned to; the size stays |
| **A + B** (or **X + Y**) together | the original size |
| Trigger | play / pause a splat video |
| Left stick | move |
| Right stick | turn 30° (left/right), rise/sink (up/down) |

- The size you choose is remembered for that scene.
- The app's 3D viewer also has a **Size in VR** box to set the starting size.
- Without a headset the page works with the mouse: it starts at the same ideal view and turns around the
  subject; **R** goes back to it, **+** and **−** change the size, **Space** plays/pauses.

## Settings

- **Also copy results to**: a folder where every result is copied when it is done.
- **Data folder**: set the environment variable `TWOD2VR_HOME` before starting the app to use another drive.

What the app makes is for **personal and research use**: MoGe-3, which measures every photo and video, does not allow commercial use, and
neither does a part of 4DAnyone. The Components page shows the licence of each model.

## Command line

`2d2vr-cli.exe` does everything the app does:

```
2d2vr-cli doctor                                  # graphics card, driver, FFmpeg
2d2vr-cli backends                                # what can run here, and why not
2d2vr-cli run photo.jpg                           # Front, Standard
2d2vr-cli run photo.jpg --coverage full --quality preview
2d2vr-cli run cat.jpg --coverage full --subject object --background scene
2d2vr-cli run clip.mp4 --video-seconds 20 --video-fps 15
2d2vr-cli run clip.mp4 --coverage half --video-start 12.5
2d2vr-cli view-vr result\export\scene.splv --size 0.9
```

## Troubleshooting

- **A job fails**: the message says why; Diagnostics and the job's `run_report.json` have the details.
- **No person is found**, or **too few of the drawn views show them as they are**: see *For good results from the sides*, or use Front.
- **Out of memory on the graphics card**: close other programs that use it (games, browsers with many tabs). Every step is tried again
  with less before giving up, and the report says so.
- **"ENTER VR" is missing**: use Chrome or Edge, and start Quest Link / SteamVR before opening the page.
- **People look too big or too small**: resize them with A/B in VR.
