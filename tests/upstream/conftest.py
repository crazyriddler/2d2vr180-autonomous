"""Number-by-number comparisons of 2D2VR's own network code with the original projects (random weights, CPU).

They need clones of the originals: set TWOD2VR_UPSTREAM to a folder holding them (names below) and run with a
Python that has the photo engine's packages. Without it every test here is skipped; docs/research/v3 records the
commits they were run against.
    InfiniSplat/                zju3dv/InfiniSplat
    facebookresearch_dinov3/    facebookresearch/dinov3
    ant-research_4DAnyone/      ant-research/4DAnyone
    idol-sdk/                   speridlabs/idol-sdk (its test also needs tensordict, plyfile, transformers and diffusers)
    gsplat/                     nerfstudio-project/gsplat, tag v1.5.3 (needs jaxtyping and rich; its kernels for the graphics card are
                                replaced by those of gsplat_kernels.py, the rest of its code runs as it is)
"""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = Path(os.environ["TWOD2VR_UPSTREAM"]) if os.environ.get("TWOD2VR_UPSTREAM") else None
sys.path.insert(0, str(ROOT / "workers"))


@pytest.fixture(scope="session")
def upstream():
    if UPSTREAM is None or not UPSTREAM.is_dir():
        pytest.skip("TWOD2VR_UPSTREAM is not set")
    pytest.importorskip("torch")
    return UPSTREAM
