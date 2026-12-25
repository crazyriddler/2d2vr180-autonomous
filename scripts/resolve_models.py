"""Resolve model metadata (exact revision, file sizes, LFS SHA256, licence, gating, tensor names and
shapes) from Hugging Face. Runs in CI; only headers are read, no weights are downloaded. The JSON it
prints is the source of config/model-manifest.json and of tests/data/state_dicts.json.gz, which the
tests compare with the network classes the workers build.

    python scripts/resolve_models.py > resolved.json
    python scripts/resolve_models.py --publish resolved.json     # as check runs (GITHUB_TOKEN)
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
import pickle
import struct
import sys
import urllib.parse
import urllib.request
import zipfile

# (repo, revision or "" for the default branch)
HF_REPOS = [
    ("AntResearch/4DAnyone", ""),
    ("AntResearch/4DAnyone", "4c80e87b805a5f8461cf339cdbe2fb4249e585aa"),
    ("ZhengPeng7/BiRefNet", ""),
    ("ZhengPeng7/BiRefNet_HR-matting", ""),
    ("ZhengPeng7/BiRefNet-portrait", ""),
    ("Comfy-Org/sam-3d-body", ""),
    ("facebook/sam-3d-body-dinov3", ""),
    ("jetjodh/sam-3d-body-dinov3", ""),
    ("gokayokyay/sam-3d-body", ""),
    ("PLUS-WAVE/InfiniSplat", ""),
    ("ritianyu/SplatAnything", ""),
    ("VAST-AI/TripoSplat", ""),
    ("PeiqingYang/MatAnyone2", ""),
]
# full tensor lists (name -> dtype, shape): safetensors headers and torch zip pickles
TENSORS = [
    "AntResearch/4DAnyone/4danyone/model.safetensors",
    "AntResearch/4DAnyone/4danyone/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors",
    "AntResearch/4DAnyone/4danyone/prompt_context.safetensors",
    "AntResearch/4DAnyone/4danyone/Wan2.2_VAE.pth",
    "AntResearch/4DAnyone/perceptual/imagenet-vgg-verydeep-19-conv.safetensors",
    "ZhengPeng7/BiRefNet/model.safetensors",
    "ZhengPeng7/BiRefNet_HR-matting/model.safetensors",
    "Comfy-Org/sam-3d-body/detection/sam_3d_body_dinov3_bf16.safetensors",
    "jetjodh/sam-3d-body-dinov3/model.ckpt",
    "gokayokyay/sam-3d-body/model.ckpt",
    "PLUS-WAVE/InfiniSplat/checkpoints/infinisplat_rgb.ckpt",
    "PLUS-WAVE/InfiniSplat/checkpoints/infinisplat_lidar.ckpt",
    "VAST-AI/TripoSplat/diffusion_models/triposplat_fp16.safetensors",
    "VAST-AI/TripoSplat/vae/triposplat_vae_decoder_fp16.safetensors",
    "VAST-AI/TripoSplat/vae/flux2-vae.safetensors",
    "VAST-AI/TripoSplat/clip_vision/dino_v3_vit_h.safetensors",
    "VAST-AI/TripoSplat/background_removal/birefnet.safetensors",
]
HF_TEXT = [  # small files whose content is needed (configs, model cards)
    "AntResearch/4DAnyone/README.md",
    "Comfy-Org/sam-3d-body/README.md",
    "jetjodh/sam-3d-body-dinov3/model_config.yaml",
    "jetjodh/sam-3d-body-dinov3/README.md",
    "gokayokyay/sam-3d-body/model_config.yaml",
    "PLUS-WAVE/InfiniSplat/README.md",
    "VAST-AI/TripoSplat/README.md",
    "ZhengPeng7/BiRefNet/config.json",
    "ZhengPeng7/BiRefNet_HR-matting/README.md",
]
HF_SEARCH = ["sam-3d-body", "4DAnyone", "InfiniSplat", "InfiniDepth"]
AGENT = {"User-Agent": "2D2VR-resolver"}


def get(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120) as r:
        return json.load(r)


def resolve_url(spec: str) -> str:
    org, name, path = spec.split("/", 2)
    return f"https://huggingface.co/{org}/{name}/resolve/main/{urllib.parse.quote(path)}"


def fetch_range(url: str, start: int, end: int) -> bytes:
    """Bytes start..end inclusive."""
    req = urllib.request.Request(url, headers={**AGENT, "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        if r.status != 206:
            raise RuntimeError(f"no range support (HTTP {r.status})")
        return r.read()


class RemoteFile(io.RawIOBase):
    """A read-only, seekable view of a remote file (1 MiB blocks through range requests)."""

    BLOCK = 1 << 20

    def __init__(self, url: str) -> None:
        self.url, self.pos, self.blocks = url, 0, {}
        req = urllib.request.Request(url, headers={**AGENT, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=300) as r:
            self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size if n < 0 else min(self.pos + n, self.size)
        out = bytearray()
        while self.pos < end:
            b = self.pos // self.BLOCK
            if b not in self.blocks:
                a = b * self.BLOCK
                self.blocks[b] = fetch_range(self.url, a, min(a + self.BLOCK, self.size) - 1)
            i = self.pos - b * self.BLOCK
            part = self.blocks[b][i:i + end - self.pos]
            out += part
            self.pos += len(part)
        return bytes(out)


def safetensors_tensors(url: str) -> dict:
    n = struct.unpack("<Q", fetch_range(url, 0, 7))[0]
    header = json.loads(fetch_range(url, 8, 8 + n - 1).decode("utf-8"))
    meta = header.pop("__metadata__", None)
    return {"metadata": {k: str(v)[:300] for k, v in (meta or {}).items()},
            "tensors": {k: [v["dtype"], v["shape"]] for k, v in header.items()}}


class _Opaque:
    """Stands for any object of the pickle that is not a tensor (never executed)."""

    def __init__(self, *args, **kwargs) -> None:
        self.args = args

    def __call__(self, *args, **kwargs):
        return _Opaque(*args)

    def __setstate__(self, state) -> None:
        self.state = state

    def __setitem__(self, key, value) -> None:
        pass

    def append(self, value) -> None:
        pass

    def extend(self, values) -> None:
        pass


class _Tensor:
    def __init__(self, dtype: str, shape) -> None:
        self.dtype, self.shape = dtype, list(shape)


def _rebuild(storage, _offset, size, *_rest) -> _Tensor:
    return _Tensor(storage[1] if isinstance(storage, tuple) else "?", size)


class _Reader(pickle.Unpickler):
    """Reads names and shapes only: no class of the file is imported, no storage is read."""

    def find_class(self, module: str, name: str):
        if (module, name) == ("collections", "OrderedDict"):
            return dict
        if module == "torch._utils" and name.startswith("_rebuild_tensor"):
            return _rebuild
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *rest: data
        if module in ("torch", "torch.storage") and name.endswith("Storage"):
            return name
        return type(name, (_Opaque,), {})

    def persistent_load(self, pid):
        kind = pid[1]
        return "storage", kind if isinstance(kind, str) else getattr(kind, "__name__", str(kind))


def pickle_tensors(url: str) -> dict:
    with zipfile.ZipFile(RemoteFile(url)) as z:
        name = next(n for n in z.namelist() if n.endswith("data.pkl"))
        root = _Reader(io.BytesIO(z.read(name))).load()
    out: dict = {}
    other: dict = {}

    def walk(node, prefix: str) -> None:
        if isinstance(node, _Tensor):
            out[prefix] = [node.dtype, node.shape]
        elif isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{prefix}.{k}" if prefix else str(k))
        elif prefix.count(".") < 3:
            other[prefix] = str(node)[:120]

    walk(root, "")
    return {"tensors": out, "other": dict(list(other.items())[:60])}


def attempt(fn, *args):
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001 - one missing file must not hide the others
        return {"error": f"{type(e).__name__}: {e}"}


def repo_info(repo: str, revision: str) -> dict:
    url = f"https://huggingface.co/api/models/{repo}" + (f"/revision/{revision}" if revision else "") + "?blobs=true"
    info = get(url)
    card = info.get("cardData") or {}
    files = {}
    for s in info.get("siblings", []):
        lfs = s.get("lfs") or {}
        files[s["rfilename"]] = {"size": lfs.get("size") or s.get("size"), "sha256": lfs.get("sha256")}
    return {"revision": info.get("sha"), "gated": info.get("gated"), "modified": info.get("lastModified"),
            "license": card.get("license"), "license_name": card.get("license_name"),
            "license_link": card.get("license_link"), "files": files}


def text(spec: str) -> str:
    with urllib.request.urlopen(urllib.request.Request(resolve_url(spec), headers=AGENT), timeout=120) as r:
        return r.read(12000).decode("utf-8", "replace")


def tensors(spec: str) -> dict:
    url = resolve_url(spec)
    return safetensors_tensors(url) if spec.endswith(".safetensors") else pickle_tensors(url)


def resolve() -> dict:
    out: dict = {"hf": {}, "tensors": {}, "text": {}, "search": {}}
    for repo, revision in HF_REPOS:
        out["hf"][repo + (f"@{revision}" if revision else "")] = attempt(repo_info, repo, revision)
    for spec in TENSORS:
        out["tensors"][spec] = attempt(tensors, spec)
    for spec in HF_TEXT:
        out["text"][spec] = attempt(text, spec)
    for q in HF_SEARCH:
        found = attempt(get, "https://huggingface.co/api/models?limit=30&search=" + urllib.parse.quote(q))
        out["search"][q] = [{k: m.get(k) for k in ("id", "gated", "downloads", "lastModified")} for m in found] \
            if isinstance(found, list) else found
    return out


def publish(path: str) -> None:
    """The JSON (gzip, base64) as the text of check runs on this commit, 60,000 characters each."""
    with open(path, "rb") as f:
        data = base64.b64encode(gzip.compress(f.read(), mtime=0)).decode("ascii")
    parts = [data[i:i + 60000] for i in range(0, len(data), 60000)]
    for i, part in enumerate(parts):
        body = json.dumps({
            "name": f"resolved-models {i + 1}/{len(parts)}", "head_sha": os.environ["GITHUB_SHA"],
            "status": "completed", "conclusion": "neutral",
            "output": {"title": "Model metadata", "summary": "gzip + base64 of resolved-models.json", "text": part},
        }).encode()
        req = urllib.request.Request(
            f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/check-runs", data=body, method="POST",
            headers={**AGENT, "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
                     "Accept": "application/vnd.github+json", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            print("published", i + 1, "of", len(parts), r.status)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--publish"]:
        publish(sys.argv[2])
    else:
        json.dump(resolve(), sys.stdout)
