# 2D2VR 3.0 — research and design

December 2026. The question: how to get precise splats of a photo or a video that can also be seen from the sides and from
behind, on one computer with an RTX 4080 (16 GB), 32 GB of RAM and Windows 11, without sending anything out of it.
Commits, licences and what has really been run of each project: `config/upstream-lock.json`.

## 1. What had failed

Versions 1.0-rc19 to rc55 asked an image model for "the same scene from 30° to the left", one view at a time, and joined the
results. Every view was plausible and none agreed with the others: a different nose, a sleeve of another length. No fusion
repairs that, and more views made it worse. The conclusion that shaped 3.0:

> Views serve a splat only if they are drawn **together** and from **known cameras**.

## 2. The proposal that started this, and what it teaches

[ComfyUI-H3AltAngle](https://github.com/CCpt5/ComfyUI-H3AltAngle) gives a second camera angle of a clip with total consistency.
It puts the clip in one half of a canvas of double width, keeps that half fixed while the video model (MiniMax H3) removes the
noise from the other, and says in the prompt that both are the same moment from two cameras. What makes it work is that the
second view is drawn *while looking at* the first one, frame by frame, in the same attention.

It cannot be used as it is here:

- the angle is described with words, so nobody knows where the second camera is, and a splat needs to know;
- one extra view at a time;
- MiniMax H3 needs about 42 GB and
  [its licence excludes the European Union](https://comfyui-wiki.com/en/tutorial/advanced/video/minimax/minimax-h3).

[CrossView-Warp](https://github.com/cseti007/ComfyUI-CrossViewWarp) improves the second point on the same model with a warped
depth map, and has the same two other problems.

**4DAnyone** ([code](https://github.com/ant-research/4DAnyone), [paper](https://arxiv.org/abs/2608.20335), SIGGRAPH Asia 2026) is the
same idea carried to the end, for people: from one video of one person it draws what up to dozens of cameras around them would
have filmed at the same time. The views are denoised together and look at each other and at the original in every layer; every
camera is known exactly, because the body is drawn as a skeleton from that camera to guide it. Its code and its checkpoint are
Apache-2.0 and it is based on a 5-billion-parameter video model (Wan 2.2), small enough to fit with some work. It is the
method used for 180° and 360°.

## 3. What else was looked at

| For | Project | Why it is or is not here |
|---|---|---|
| A photo or frame → splats | [InfiniSplat](https://github.com/zju3dv/InfiniSplat) v1 (SIGGRAPH Asia 2026) | **Used.** Splats at any resolution from a depth network prompted with a real measurement |
| | InfiniSplat v2/v3, SplatAnything | several views as input; v3 weighs 16.4 GB. Not for one picture on 16 GB |
| | Apple SHARP (2D2VR 2.0) | replaced: a fixed grid of 1.18 million splats, and a depth of its own that must be corrected |
| | [Image2Splat](https://github.com/romanpillai/Image2Splat) | the same recipe as here (a camera path from the photo's depth, a video model, training), but the video is made in a paid cloud service: the photos would leave the computer |
| An object, all sides | [Idol](https://github.com/speridlabs/idol-sdk) (SperidLabs, October 2026) | **Used.** One photo → up to 1,048,576 splats and the camera it was seen from, Apache-2.0, 7.2 GB |
| | [TripoSplat](https://github.com/VAST-AI-Research/TripoSplat) (May 2026) | was used until Idol came out: up to 262,144 splats and no camera. Idol's authors measure Idol ahead of it in [their own benchmark](https://github.com/speridlabs/idol-sdk): 12.3 dB against 11.8, CLIP 0.885 against 0.868 |
| A person, all sides | [4DAnyone](https://github.com/ant-research/4DAnyone) | **Used** (section 2) |
| | [LHM](https://github.com/aigc3d/LHM), LHM++ and other one-pass avatars | seconds instead of minutes, but clothes, hair and face lose their detail |
| | [FastAvatar](https://github.com/hliang2/FastAvatar) | heads only |
| | [OpenPersonGS](https://github.com/justianbuilds/OpenPersonGS) | a turntable video, a visual hull and repairs zone by zone, steered by a coding agent through eight stages; verified by its author on 24 GB |
| | [HumanDreamer-X](https://arxiv.org/pdf/2504.03536), [Diffuman4D](https://arxiv.org/pdf/2507.13344) | the first repairs views after the fact; the second needs several real cameras |
| | Mono4D, Splatialize, Flex4DHuman, GAMMA, SplatFlux, PointSplatV2, RiGS | papers of 2026 that would compete with 4DAnyone; no usable code or weights published yet |
| A scene, other angles | [NeoVerse](https://github.com/IamCreateAI/NeoVerse) (CVPR 2026) | the closest thing for any scene: 74 GB of VRAM, 38 GB in its low-memory mode |
| | [FrameCrafter](https://github.com/szqwu/FrameCrafter), [GeoNVS](https://github.com/MinJunKang/GeoNVS), RealCam, PostCam, WorldForge V2, Re-Aim, VGGT-Diff, PhGS | they need several real views, or 24 GB and more, or do not draw the views at the same time |
| Depth of a photo | [MoGe-3](https://github.com/microsoft/MoGe) | **Used.** Metric, with the lens, and proven on this card with 2.0. Microsoft now publishes its weights for non-commercial use only |
| Depth of a video | DepthCrafter, Depth Anything Video, oVDA | steady but not metric. MoGe-3 per frame, with a stabiliser of our own, is both |
| The body | [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) + [MHR](https://github.com/facebookresearch/MHR) | **Used.** Skeleton and skin, hands included |
| Cut-outs | [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | **Used.** Hair-fine outlines, MIT |
| Shape of people | [Sapiens2](https://github.com/facebookresearch/sapiens2) | **Used.** The relief of faces, hands and folds |
| Splat training | [gsplat](https://github.com/nerfstudio-project/gsplat) | **Used**, with its ready-built Windows package |

So on 16 GB, today, "from every side" is possible for **people** (photo and video) and for **objects and animals** (photo). For
whole scenes, and for things other than people in a video, it is not, and the app says so instead of offering something poor.

## 4. The three engines

### Front — any photo or video

1. **Measure.** MoGe-3 gives metres and the lens. A photo is measured several times (itself, its mirror image, a coarser pass)
   and the median is taken; the lens in the EXIF is checked against what the networks see.
2. **People.** Sapiens2 predicts the 3D shape of the people, which replaces the flatter one of the scene inside their outline,
   and its distance is the second clue of the real size.
3. **Relief.** InfiniSplat's depth network receives that measurement as a prompt and answers at any point: fine relief and clean
   edges, at 0.8 to 4 million points for a photo. It is then tied to the measurement, so that its scale cannot drift.
4. **Splats.** Its second head gives size, turn, colour and opacity of each one. Splats between a silhouette and what is behind
   are left out (they would be seen as trails in VR), and a narrow strip continues the background behind the silhouettes, so that
   a small movement of the head opens no gap.
5. **Fit** (photos, Standard and Maximum). The splats are corrected against the photo's own pixels: colour, opacity and size; what
   is hidden is left alone.

A **video** keeps one lens, one scale and one nearest point for every shot, and its splats sit at fixed points of the picture: the
order is always the same, which the players need. A stabiliser follows the depth from one frame to the next (optical flow, a global
and a local correction, and a hold where nothing changes) without freezing real movement.

### A person — 180° and 360°, photo and video

1. **Body.** MoGe-3 (lens, floor), Sapiens2 (who is a person), BiRefNet (outline) and SAM 3D Body (skeleton and skin in every
   frame). The movement is steadied, the vertical comes from the floor and the walls, and the cameras are placed around.
2. **Views.** 4DAnyone draws 6 to 48 views in groups of six. With more than one group a first round of six reference views is
   made, which the rest look at, as its authors do. Every view is cut out and compared with the skeleton it had to follow: the
   ones that do not match are thrown away, and with too few good ones the job says so instead of making a bad splat.
3. **Learn.** The splats do not start from nothing: the outlines carve a solid, the relief that Sapiens2 sees in the filmed and in
   the drawn pictures is aligned to it, and the splats are laid on that surface, three times denser where the camera really saw.
   Then they learn with gsplat. The original at full resolution is used in half of the steps, so it rules over what was imagined.
   Small colour differences and shifts of each drawn view are absorbed by per-view corrections, not by the splats; so are the details
   that a view puts a few pixels off, with a coarse net of slips per view that bends the drawing only while it is compared (the idea of
   [World Reconstruction From Inconsistent Views](https://arxiv.org/abs/2603.16736), simplified). A network that recognises things
   (VGG-19) also compares the pictures in the last quarter, as the authors of 4DAnyone do.
   In a video a single set of splats is carried by about 1,200 handles on the skin, with a small correction per moment.
4. **Scene** (if chosen). The front engine rebuilds the scene without the person, and both are joined at the measured size.

### An object or an animal — 360°, photo

BiRefNet cuts it out and Idol imagines it whole. Where the photo saw it from is found by drawing the object from many places, the one
that Idol believes among them, and refining the best until it matches. In Maximum the object is imagined three times and the one that
looks most like the photo stays. MoGe-3 gives its distance and size. Then the colours are fitted to the photo and, if chosen, the
scene is rebuilt behind.

## 5. Making it fit in 16 GB

| Step | As published | Here |
|---|---|---|
| 4DAnyone, network | 24 GB | what fits of its 30 blocks stays on the card and the others wait in RAM; one step of 6 + 2 views needs 2.07 GiB besides the weights |
| 4DAnyone, video autoencoder | whole picture, 8.2 GiB | in 2 or 4 parts with overlap (5.0 or 3.7 GiB), chosen by the free memory |
| 4DAnyone, files | mapped files, which Windows charges in full to the page file | read tensor by tensor (`workers/tensor_file.py`) |
| InfiniSplat | its own repository (900 MB) and environment | an inference-only version of the network (`workers/infinisplat_net.py`) |
| Idol | its SDK, with a CUDA kernel compiled on the first run and image encoders behind a form | an inference-only version in one file (`workers/idol.py`), without compiling, with ungated copies of the same encoders |

Every stage is a separate process, so its memory is always given back. When one runs out of memory it is tried again with less,
and the report says so.

## 6. Adaptations that nobody has published

- **A photo in 4DAnyone.** It expects a video. The photo is repeated as a still clip (121 frames, 33 in Preview). Its authors do not
  describe it; the check of every view is the safety net.
- **InfiniSplat on video.** It is a network for still pictures. Fixed points, a stabilised prompt and a hold on the splats' numbers
  make it steady.
- **Several tries of an object.** Drawing each one over the photo and keeping the closest is an addition of 2D2VR.

## 7. What has been verified, and what has not

There was no graphics card and no access to the model files during development. So:

| Verified | How |
|---|---|
| InfiniSplat and Idol rewritten = original | the same random weights give the same numbers (`tests/upstream`); Idol's image encoders too, against transformers and diffusers |
| 4DAnyone's work reorganised = original | the same, on small networks (`tests/engines/test_views_net.py`) |
| Names and shapes of every tensor | against the headers of the published files |
| Memory of the views | with fake tensors, at full size |
| BiRefNet | its official weights on four real pictures: very good outlines, and the same ones in the 16 bits of the card (overlap over 0.997) |
| Movement of the skin | on the official MHR mesh: 0.2 mm of mean error |
| Object's viewpoint | synthetic animal: within 1.5° and 3 cm |
| Trainer | synthetic actor of 430–580 pixels, 200–300 steps: unseen views at 24–28 dB (photo) and 24–25 dB (video), and a surface within 5 mm. A best case: its clothes move exactly with the skin |
| Views that do not agree | a mannequin dressed in photographs, 360 pixels high, whose generated views have their details 1.3 pixels off on average and are softer: with the slips, new views of a photo gain 1.0 dB and those of a clip 0.7 dB, and the filmed one 0.6 dB. When the views agree perfectly, the difference is within 0.3 dB. How much 4DAnyone's views disagree is not known yet: the report of each job says it (`views_off_px`) |
| Comparison by VGG-19 | with the authors' filters (Keras' copy of them): its gradient in the 16 bits used on the card is the exact one (0.998); a weight of 0.2 brings all of its gain, 0.5 starts to cost likeness |
| Drawing of the splats | the reserve renderer in PyTorch = gsplat's own reference, picture and gradients. A person also learns through gsplat's own Python code, with only its CUDA kernels replaced by ones for the CPU (`tests/upstream/test_gsplat_upstream.py`) |
| Installation | both runtimes on a clean Windows in CI, and the engines' tests inside them |

**Not verified: any of the new networks with their real weights on the RTX 4080, their real quality, and the times**, which are
estimates from the authors' figures. MoGe-3, Sapiens2 and gsplat did run there with 2.0.

## 8. For later

- A quick arc for people: six views at ±30°, about 4 minutes, between Front and 180°.
- In Maximum, a second set of views framed on the head and shoulders.
- Scenes from all around, when something like NeoVerse fits in 16 GB.
- MiniMax H3 is not an option in the EU while its licence stays as it is.

## 9. Sources

- 4DAnyone: [project page](https://4danyone.github.io), [weights](https://huggingface.co/AntResearch/4DAnyone),
  [low-memory fork](https://github.com/tahakhorsand/4D-Anyone-LowVRAM), [workbench](https://github.com/pareekshit28/4danyone-workbench),
  [ComfyUI-SplatKit](https://github.com/mickmumpitz/ComfyUI-SplatKit)
- InfiniSplat: [paper](https://arxiv.org/html/2608.02437), [v2](https://arxiv.org/abs/2610.20341), [v3](https://arxiv.org/html/2611.08264),
  [weights](https://huggingface.co/PLUS-WAVE/InfiniSplat)
- Idol: [weights](https://huggingface.co/speridlabs/idol), [news](https://comfyui-wiki.com/en/news/2026-10-28-speridlabs-idol);
  TripoSplat: [paper](https://arxiv.org/abs/2605.16355), [weights](https://huggingface.co/VAST-AI/TripoSplat)
- MoGe-3's licence: [its page](https://huggingface.co/microsoft/moge-3-vitl) (CC BY-NC-SA 4.0; until December it was offered at
  [another address](https://huggingface.co/Ruicheng/moge-3-vitl); the files are identical)
- NeoVerse: [paper](https://arxiv.org/abs/2601.00393)
- Lists: [awesome-4dgs](https://github.com/awesome-4dgs/awesome-4dgs)
- Papers without usable code: [Mono4D](https://arxiv.org/pdf/2612.14568), [Splatialize](https://arxiv.org/pdf/2612.01512),
  [Flex4DHuman](https://arxiv.org/pdf/2606.13655), [GAMMA](https://arxiv.org/pdf/2612.04905), [SplatFlux](https://arxiv.org/pdf/2610.28257),
  [PointSplatV2](https://arxiv.org/pdf/2612.11717), [RiGS](https://arxiv.org/pdf/2605.23672)
