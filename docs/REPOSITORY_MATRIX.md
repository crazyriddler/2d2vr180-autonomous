# Upstream repositories

What each outside project does for 2D2VR 3.0, and the ones that were studied and left out. Exact commits, licences and what was copied or
rewritten: `config/upstream-lock.json`. Files, sizes and hashes of the models: `config/model-manifest.json`. The reasons, with their sources:
[research/v3-angles-and-splats.md](research/v3-angles-and-splats.md). Checked on 2026-12-26.

## In the app

| Project | What for | Code / models | On 16 GB |
|---|---|---|---|
| MoGe-3 (Microsoft) | depth in metres, lens, level | MIT / CC BY-NC-SA 4.0 | runs on the owner's card (2.0) |
| InfiniSplat (Zhejiang University) | splats from the front, fed with that depth | Project Registration License, both | expected |
| Sapiens2 (Meta) | which pixels are people, and their shape | Sapiens2 License, both | runs on the owner's card (2.0) |
| SAM 3D Body and MHR (Meta) | skeleton, skin and movement of a person | SAM License and Apache-2.0, both | expected |
| 4DAnyone (Ant Group) | what other cameras around a person would have seen | Apache-2.0 / Apache-2.0, its fast adapter CC BY-NC-SA 4.0 | with the app's own memory plan |
| Wan 2.2 (Alibaba) | the picture encoder that 4DAnyone uses | Apache-2.0, both | in parts |
| Idol (SperidLabs) | a whole object from a photo | Apache-2.0, both | 7.2 GB, says its author |
| TripoSplat (VAST) | Idol's two image encoders, which it offers without a form | MIT / DINOv3 License and Apache-2.0 | see Idol |
| BiRefNet | cutting the subject out | MIT, both | yes |
| gsplat (Nerfstudio) | drawing and learning splats | Apache-2.0 / none | runs on the owner's card (2.0) |
| ComfyUI-SplatKit | the idea of its splat cleaning | MIT / none | - |
| splaTV | the player's drawing code | MIT / none | - |
| uv, FFmpeg | installing the engines; reading videos | MIT or Apache-2.0; GPL-3.0 (separate program) | - |

## Studied and left out

| Project | Why not |
|---|---|
| ComfyUI-H3AltAngle and MiniMax H3 (the owner's link) | The method is the one 3.0 follows: all angles together, from known cameras. The model has 33 billion parameters, far more than this card holds, and its licence leaves out the European Union |
| CrossView-Warp, 3DREAL and other adapters for H3 and LTX | the same models, or views too free to make splats from |
| NeoVerse | general scenes in motion, but about 74 GB of graphics memory (38 GB in its low mode) |
| InfiniSplat v3 / SplatAnything | made for several pictures of the same thing, and the model alone is 16.4 GB |
| SHARP (Apple), used in 2.0 | a fixed grid of 1.18 million splats, and a depth of its own that had to be corrected; InfiniSplat starts from the measured one |
| Qwen views, VGGT and training on them, used in 1.x | views drawn one by one never agree with each other |
| comfyui-cumuli | its licence does not allow it to be copied; only read |

## Rules

- A model's licence is never inferred from its code's. Models are downloaded after the user has seen the licence, from the
  pages of their authors; only SAM 3D Body comes from an open copy with the same SHA-256, because Meta's page asks for a form. Nothing is packaged.
- Categories in the lock file: `reference-only`, `local-user-only`, `redistributable`, `redistributable-code-restricted-model`, `blocked`.
