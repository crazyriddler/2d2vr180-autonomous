# 2D2VR 3.0.0-rc1 — splats from the front, from 180° and from 360°

Photo and video start again from zero: new methods, new models, new options. The window, the results, the 3D viewer and the VR player are
those of 2.0 and work as before.

**Test version.** There was no graphics card where it was built. Installing, every step and all the code around the models are tested, on
Windows too; the new models have **not** run yet with their real weights on an RTX 4080. Quality and times are still to be seen: if
something fails, the job's `run_report.json` and log say where.

## What you can choose now

| | What you get | Works with |
|---|---|---|
| **Front** | what the camera saw, with real depth. The fastest and most faithful | any photo or video |
| **180°** | a person, from their front and both sides | photos, and 4-5 s of video, of one person |
| **360°** | a person, back included; or a whole object or animal | the same, and photos of objects and animals |

Besides: *of whom* (automatic, a person, an object or animal), *around them* (nothing, or their scene), and *quality* (Preview, Standard,
Maximum), each with its time. The eye distance, the CPU mode and the licence profile are gone.

## How it works now

**Seen from the sides.** In 1.0 an AI drew each angle on its own, and no two agreed: that is why it never worked. Now
[4DAnyone](https://github.com/ant-research/4DAnyone) draws 6 to 48 views of the person **all at the same time, each looking at the others
and at the original, from cameras whose place is known**. It is the idea of
[ComfyUI-H3AltAngle](https://github.com/CCpt5/ComfyUI-H3AltAngle) (a second angle drawn while looking at the first), taken to many angles.
Each view is checked against the person's body, and the bad ones are thrown away. The splats are laid on the measured body and learn from
those views and, above all, from your photo or video at full resolution. Where a view puts a detail a few pixels off, it is moved back to
its place while learning, so that small disagreements do not blur the person.

**Front.** MoGe-3 measures in metres, Sapiens2 gives people their relief, and
[InfiniSplat](https://github.com/zju3dv/InfiniSplat) draws the fine relief and turns it into up to 3.5 million splats for a photo and
655,000 in every frame of a video. Splats that would float between a person and the background are left out.

**Objects and animals.** [Idol](https://github.com/speridlabs/idol-sdk) imagines the whole thing with up to a million splats. It is put
where the photo saw it, at its size. In Maximum it is imagined three times and the one closest to the photo stays.

## Times on an RTX 4080 (estimates)

| | Preview | Standard | Maximum |
|---|---|---|---|
| Photo, Front | 35 s | 1.5 min | 3 min |
| Photo, person 180° / 360° | 5 / 8 min | 20 / 30 min | 35 / 50 min |
| Photo, object 360° | 1.5 min | 2.5 min | 5 min |
| Video, Front, 10 s at 30 fps | 5 min | 8 min | 12 min |
| Video, person 180° / 360°, 4 s | 13 / 20 min | 25 / 35 min | 40 / 55 min |

## Installing it

- Unpack the ZIP or run the setup over the old version: results and models are kept.
- The new models are about **26 GB**. If you only want Front, about 3 GB: the page offers what each choice needs.
- The main engine has to be updated. If you come from 2.0 its PyTorch stays: about 0.1 GB, less than a minute.
- Components → **Delete them** frees about 11 GB of models that are not used any more (SHARP, Depth Pro and others).

## Good to know

- What the camera did not see is **imagined**: plausible, not real.
- 180° and 360° in video are only for **one person** and at most 121 frames (4 to 5 seconds). For whole scenes from all around there is
  still nothing that fits in 16 GB.
- A photo of a person works by giving 4DAnyone a still clip made of that photo. Its authors do not describe that use: it may work less
  well than with a video.
- **Licences**: the models are for personal and research use. MoGe-3 has changed: Microsoft now offers the same files only for
  non-commercial use. SAM 3D Body comes from an ungated copy whose files are identical to Meta's. The details are in
  `THIRD_PARTY_NOTICES.md` and on the Components page.

More: [user guide](https://github.com/crazyriddler/2d2vr180-autonomous/blob/claude/elegant-clarke-y966th/docs/USER_GUIDE.md) ·
[research and design](https://github.com/crazyriddler/2d2vr180-autonomous/blob/claude/elegant-clarke-y966th/docs/research/v3-angles-and-splats.md) ·
[notes of 2.0 and before](https://github.com/crazyriddler/2d2vr180-autonomous/blob/claude/elegant-clarke-y966th/docs/RELEASE_NOTES_2.0.md)
