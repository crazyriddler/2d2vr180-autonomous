# Third-party notices — 2D2VR

2D2VR itself is MIT-licensed (see LICENSE). The Windows package bundles or downloads the components below.
**No model weights are bundled**: the app downloads them from the pages named here, after showing their licence.

**The models are for personal and research use.** MoGe-3, which measures every photo and video, does not allow commercial use.

## Bundled in the installer / portable ZIP

| Component | Version | Licence | Notes |
|---|---|---|---|
| Python runtime (via PyInstaller) | 3.11 | PSF-2.0 | application interpreter |
| NumPy | 2.4.6 | BSD-3-Clause | |
| Pillow | 12.3.0 | MIT-CMU (HPND) | |
| Qt for Python (PySide6-Essentials, shiboken6) | 6.11.2 | LGPL-3.0 | dynamically linked; the unmodified Qt libraries in the install folder may be replaced by the user |
| uv | 0.12.19 | MIT OR Apache-2.0 | bin/uv.exe: installs the engines |
| FFmpeg | 7.1 (imageio-ffmpeg 0.6.0 build) | **GPL-3.0-or-later** | bin/ffmpeg.exe, run as a separate process. Source: https://ffmpeg.org/releases/ffmpeg-7.1.tar.xz ; configuration: `ffmpeg -buildconf` |

Source code of others inside the app's own files. The licence texts are next to them:

| File | From | Licence |
|---|---|---|
| assets/webxr/player.js: the splat rasteriser | splaTV / splat, Kevin Kwok (antimatter15), adapted | MIT: assets/webxr/LICENSE-splatv.txt |
| workers/infinisplat_net.py: inference-only version of the network | [InfiniSplat](https://github.com/zju3dv/InfiniSplat), Copyright (c) 2026 ZJU3DV Group at Zhejiang University | Project Registration License v1.0: workers/LICENSE-infinisplat.md. Free for research, education and personal use; companies must register each project |
| the same file, class BasicEncoder | after [CoTracker](https://github.com/facebookresearch/co-tracker), Copyright (c) Meta Platforms, Inc. and affiliates | CC BY-NC 4.0 |
| workers/idol.py: inference-only version of the networks and the sampler | [Idol](https://github.com/speridlabs/idol-sdk), SperidLabs; its denoiser comes from diffusers, Copyright 2025 The Wan Team and The HuggingFace Team | Apache-2.0: workers/LICENSE-idol.txt |
| workers/views_net.py: another way of laying out the work of the network | [4DAnyone](https://github.com/ant-research/4DAnyone), Copyright 2026 4DAnyone authors | Apache-2.0 (the same text) |
| workers/triposplat_model.py: DINOv3, the encoder of FLUX.2 and BiRefNet, unchanged | [TripoSplat](https://github.com/VAST-AI-Research/TripoSplat), Copyright (c) 2026 VAST; BiRefNet by Peng Zheng (MIT) | MIT: workers/LICENSE-triposplat.txt |
| workers/sapiens2_backbone.py (unchanged) and the two heads of workers/human_geometry.py | [Sapiens2](https://github.com/facebookresearch/sapiens2), Meta | Sapiens2 License: workers/LICENSE-sapiens2.md |
| workers/human_body.py: the settings of the network | [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), Meta | SAM License |
| workers/train_person.py, `tidy`: checks for stray splats | [ComfyUI-SplatKit](https://github.com/mickmumpitz/ComfyUI-SplatKit), Copyright (c) 2026 mickmumpitz | MIT |

## Downloaded on demand into %LOCALAPPDATA%\2D2VR (never bundled)

**Engines** (config/runtime-manifest.json): Python (PSF-2.0), PyTorch and torchvision (BSD-3-Clause; they carry NVIDIA's CUDA libraries
under the NVIDIA EULA), gsplat (Apache-2.0), OpenCV (Apache-2.0), SciPy (BSD-3-Clause), timm (Apache-2.0), triton-windows (MIT) and
their dependencies; and the code of MoGe (MIT), utils3d-moge and pipeline (MIT), FlexGEMM (MIT), 4DAnyone (Apache-2.0; its skeleton comes
from Sapiens2), DINOv3 (DINOv3 License) and SAM 3D Body (SAM License).

**Models** (config/model-manifest.json):

| Model | Page | Licence | Commercial use |
|---|---|---|---|
| MoGe-3 ViT-L and ViT-G (Microsoft) | [L](https://huggingface.co/microsoft/moge-3-vitl), [G](https://huggingface.co/microsoft/moge-3-vitg) | CC BY-NC-SA 4.0 | **no** |
| InfiniSplat, depth-prompted (Zhejiang University) | [page](https://huggingface.co/PLUS-WAVE/InfiniSplat) | Project Registration License v1.0; its image network, DINOv3 License | yes, registering each project |
| Sapiens2 seg 0.4B and pointmap 1B (Meta) | [seg](https://huggingface.co/facebook/sapiens2-seg-0.4b), [pointmap](https://huggingface.co/facebook/sapiens2-pointmap-1b) | Sapiens2 License: no surveillance, biometric processing or deceptive content, among others | yes, within those limits |
| 4DAnyone (Ant Research) | [page](https://huggingface.co/AntResearch/4DAnyone) | Apache-2.0 | yes |
| — Wan 2.2 autoencoder and text (Alibaba) | the same | Apache-2.0 | yes |
| — 4-step adapter, Wan2.2-TI2V-5B-Turbo (quanhaol, through Kijai) | the same | CC BY-NC-SA 4.0 | **no** |
| — VGG-19 filters (Karen Simonyan and Andrew Zisserman; converted) | the same | CC BY 4.0 | yes |
| SAM 3D Body with DINOv3, and the MHR body rig (Meta) | [copy without a form](https://huggingface.co/jetjodh/sam-3d-body-dinov3) of [Meta's page](https://huggingface.co/facebook/sam-3d-body-dinov3); the files are identical (same SHA256) | SAM License: no military, weapons, nuclear or espionage uses; MHR Apache-2.0 | yes |
| BiRefNet (Peng Zheng) | [page](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT | yes |
| Idol (SperidLabs) | [page](https://huggingface.co/speridlabs/idol) | Apache-2.0 | yes |
| — DINOv3 ViT-H+ (Meta) and the encoder of FLUX.2 (Black Forest Labs), as offered with TripoSplat | [page](https://huggingface.co/VAST-AI/TripoSplat) | DINOv3 License; Apache-2.0 | see the DINOv3 License |

MoGe-3's authors ask for this notice: *"This model was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset
License Agreement for Non-Commercial Use, available at https://waymo.com/open/terms, and your access and use of such work are governed by
the terms and conditions therein."*
