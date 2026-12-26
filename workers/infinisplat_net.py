"""InfiniSplat v1 for the front engine (2D2VR 3.0) - runtime 'photo-cu128'.

InfiniSplat (zju3dv, SIGGRAPH Asia 2026, arXiv 2608.02437; github.com/zju3dv/InfiniSplat 8e8c2f3) turns one
picture and a metric depth map into 3D Gaussians through *implicit* heads: any point of the picture can be asked
for its depth (InfiniDepth, prompted with the metric depth) and for its Gaussian, so the splats are not tied to
the pixels of a network's output. 2D2VR uses that twice: photos get as many splats as their detail deserves, and
videos ask for the same points in every frame, which is what a splat video needs.

This file is a compact inference-only rewrite of the network of ``infinisplat_lidar.ckpt`` (the depth-prompted
variant): same parameter names, loaded strictly, and compared number by number with the original code
(tests/upstream/test_infinisplat_upstream.py; tests/engines checks it against the released file's weight
names and shapes). What was changed on purpose:
  * the prompts are given as a list of points (the original builds a sparse map first);
  * distances are handled relative to the prompts' median, so close-ups under 1 m work like any other photo;
  * the nearest depth is a robust one (a single wrong pixel cannot squash the rest of the scene);
  * the Gaussians are composed directly in the camera's frame (metres, OpenCV axes).
The DINOv3 ViT-L/16 code comes from the pinned ``dinov3`` package (facebookresearch/dinov3).

InfiniSplat is Copyright (c) 2026 ZJU3DV Group at Zhejiang University, Project Registration License v1.0:
workers/LICENSE-infinisplat.md. BasicEncoder follows the one of CoTracker, Copyright (c) Meta Platforms, Inc. and
affiliates, CC BY-NC 4.0.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NET_H, NET_W = 1152, 1536          # the size the network was made for (rows, columns)
PATCH = 16
LAYERS = (4, 11, 17, 23)           # ViT-L blocks the original asks for (only the last one is used)
VERTEX, FACE = 0, 1                # where a sample comes from: a pixel of the depth map, or inside a triangle
MAX_REL_DEPTH = 100.0              # depths are clamped to this many times the nearest one


# ---------------------------------------------------------------------------------------------- building blocks

class _Residual(nn.Module):
    def __init__(self, c_in, c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c, 3, padding=1, stride=stride)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.norm1, self.norm2 = nn.InstanceNorm2d(c), nn.InstanceNorm2d(c)
        self.downsample = None if stride == 1 else nn.Sequential(nn.Conv2d(c_in, c, 1, stride=stride),
                                                                 nn.InstanceNorm2d(c))

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(x)))
        y = F.relu(self.norm2(self.conv2(y)))
        return F.relu((x if self.downsample is None else self.downsample(x)) + y)


class BasicEncoder(nn.Module):
    """Fine picture features at a quarter of the size (128 channels)."""

    def __init__(self, c=128):
        super().__init__()
        dims = (c // 2, c // 4 * 3, c, c)
        self.norm1, self.norm2 = nn.InstanceNorm2d(c // 2), nn.InstanceNorm2d(c * 2)
        self.conv1 = nn.Conv2d(3, c // 2, 7, stride=2, padding=3)
        cur = c // 2
        for i, d in enumerate(dims):
            setattr(self, f"layer{i + 1}", nn.Sequential(_Residual(cur, d, 1 if i == 0 else 2), _Residual(d, d)))
            cur = d
        self.conv2 = nn.Conv2d(sum(dims), c * 2, 3, padding=1)
        self.conv3 = nn.Conv2d(c * 2, c, 1)

    def forward(self, x):
        size = (x.shape[-2] // 4, x.shape[-1] // 4)
        x = F.relu(self.norm1(self.conv1(x)))
        levels = []
        for i in range(4):
            x = getattr(self, f"layer{i + 1}")(x)
            levels.append(F.interpolate(x, size, mode="bilinear", align_corners=True))
        return self.conv3(F.relu(self.norm2(self.conv2(torch.cat(levels, 1)))))


class _Mlp(nn.Module):
    def __init__(self, dims):
        super().__init__()
        layers = []
        for a, b in zip(dims[:-2], dims[1:-1]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.layers = nn.Sequential(*layers, nn.Linear(dims[-2], dims[-1]))

    def forward(self, x):
        return self.layers(x)


class _PromptAttention(nn.Module):
    """Self-attention whose queries and keys carry the position (added, then normalised per head)."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim // heads), nn.LayerNorm(dim // heads)

    def forward(self, x, pe):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).unbind(2)
        pe = pe.reshape(pe.shape[0], n, self.heads, c // self.heads)
        q, k = self.norm1(q + pe).to(v.dtype), self.norm2(k + pe).to(v.dtype)
        x = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class _Ffn(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, dim * 4), nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class _PromptBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn, self.mlp = _PromptAttention(dim, heads), _Ffn(dim)
        self.sep, self.sep_pe = nn.Parameter(torch.randn(1, 1, dim)), nn.Parameter(torch.randn(1, 1, dim))

    def forward(self, x, x_pe, ctx, ctx_pe):
        n = x.shape[1]
        t = torch.cat([x, self.sep, ctx], 1)
        t = t + self.attn(self.norm1(t), torch.cat([x_pe, self.sep_pe, ctx_pe], 1))
        t = t + self.mlp(self.norm2(t))
        return t[:, :n], t[:, n + 1:]


class _FourierPe(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("positional_encoding_gaussian_matrix", torch.randn(2, n))

    def forward(self, xy):                     # (..., 2) x, y in [0, 1]
        a = 2 * math.pi * ((2 * xy - 1) @ self.positional_encoding_gaussian_matrix)
        return torch.cat([a.sin(), a.cos()], -1)


class PromptModel(nn.Module):
    """Tells the picture's tokens the measured depth of some points."""

    def __init__(self, dim=1024, blocks=4, heads=4):
        super().__init__()
        self.pe_layer = _FourierPe(dim // 2)
        self.prompt_blocks = nn.ModuleList([_PromptBlock(dim, heads) for _ in range(blocks)])
        self.depth2feature = nn.Sequential(nn.Linear(1, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim))

    def forward(self, tokens, ph, pw, xy, disparity):
        dev = tokens.device
        ys = (torch.arange(ph, device=dev, dtype=torch.float32) + 0.5) / ph
        xs = (torch.arange(pw, device=dev, dtype=torch.float32) + 0.5) / pw
        grid = torch.stack([xs[None].expand(ph, pw), ys[:, None].expand(ph, pw)], -1)
        x_pe = self.pe_layer(grid).reshape(1, ph * pw, -1)
        ctx, ctx_pe = self.depth2feature(disparity[:, None])[None], self.pe_layer(xy)[None]
        x = tokens
        with _autocast(dev):
            for b in self.prompt_blocks:
                x, ctx = b(x, x_pe, ctx, ctx_pe)
        return x


def _autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def _vit_l():
    """DINOv3 ViT-L/16 without weights (they come with the checkpoint)."""
    from dinov3.hub.backbones import dinov3_vitl16

    return dinov3_vitl16(pretrained=False)


def _grid(fmap, yx):
    """Bilinear values of a feature map (1,C,h,w) at points (N,2) given as y, x in [-1, 1] -> (N,C)."""
    g = yx.clamp(-1 + 1e-6, 1 - 1e-6).flip(-1)[None, None]
    return F.grid_sample(fmap, g, mode="bilinear", align_corners=False)[0, :, 0].T


class _Imagenet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def tokens(self, vit, image):
        with _autocast(image.device):
            return vit.get_intermediate_layers((image - self._mean) / self._std, n=list(LAYERS[-1:]),
                                               return_class_token=True)[0][0]


def _to_map(tokens, ph, pw):
    return tokens.permute(0, 2, 1).reshape(tokens.shape[0], -1, ph, pw)


# ---------------------------------------------------------------------------------------------------- networks

class InfiniDepth(_Imagenet):
    """Depth of any point of a picture, following the measured depth of ~1500 points of it."""

    def __init__(self, vit, dim=1024):
        super().__init__()
        self.pretrained = vit
        self.basic_encoder = BasicEncoder()
        self.prompt_model = nn.Module()
        self.prompt_model.prompt_model = nn.ModuleList([PromptModel(dim)])
        self.depth_implicit_head = nn.Module()
        self.depth_implicit_head.out_layer = _Mlp((dim + 128, 1024, 256, 32, 1))

    def encode(self, image, xy, depth):
        """image (1,3,H,W) in [0,1]; prompts: xy (M,2) in [0,1] and their depth (M,)."""
        ph, pw = image.shape[-2] // PATCH, image.shape[-1] // PATCH
        disp = 1.0 / depth
        med = torch.quantile(disp, 0.5)
        tokens = self.tokens(self.pretrained, image)
        tokens = self.prompt_model.prompt_model[0](tokens, ph, pw, xy, disp / med)
        return {"map": _to_map(tokens, ph, pw).float(), "fine": self.basic_encoder(2.0 * image - 1.0).float(),
                "median": med}

    def query(self, feats, yx, batch=100_000, far=300.0):
        """Depth (N,) at points (N,2) given as y, x in [-1, 1]."""
        out = []
        for s in range(0, len(yx), batch):
            c = yx[s:s + batch]
            out.append(self.depth_implicit_head.out_layer(torch.cat([_grid(feats["map"], c),
                                                                     _grid(feats["fine"], c)], -1))[:, 0])
        disp = torch.cat(out) * feats["median"]
        return 1.0 / disp.clamp(min=1.0 / far)


class ImageBranch(_Imagenet):
    def __init__(self, vit):
        super().__init__()
        self.backbone = vit
        self.basic_encoder = BasicEncoder()

    def encode(self, image):
        ph, pw = image.shape[-2] // PATCH, image.shape[-1] // PATCH
        return {"map": _to_map(self.tokens(self.backbone, image), ph, pw).float(),
                "fine": self.basic_encoder(2.0 * image - 1.0).float()}


class GaussianHead(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.gate_proj = nn.Linear(128, dim)
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.out_layer = _Mlp((dim, 1024, 256, 64, 14))

    def query(self, feats, yx, batch=80_000):
        """The 14 raw Gaussian numbers (N,14) of points (N,2) given as y, x in [-1, 1]."""
        out = []
        for s in range(0, len(yx), batch):
            c = yx[s:s + batch]
            a, b = _grid(feats["map"], c), self.gate_proj(_grid(feats["fine"], c))
            g = self.gate(torch.cat([a, b], -1))
            out.append(self.out_layer(g * a + (1 - g) * b))
        return torch.cat(out)


PARTS = {"depth": "encoder.depth_predictor.model.", "image": "encoder.image_feature_branch.",
         "head": "encoder.implicit_gs_head."}


class InfiniSplat(nn.Module):
    def __init__(self, vit=_vit_l, dim=1024):
        super().__init__()
        self.depth = InfiniDepth(vit(), dim)
        self.image = ImageBranch(vit())
        self.head = GaussianHead(dim)


def checkpoint_parts(state):
    """The checkpoint's weights under this file's names (depth., image., head.)."""
    state = state.get("state_dict", state)
    out = {}
    for k, v in state.items():
        for part, prefix in PARTS.items():
            if k.startswith(prefix):
                out[f"{part}.{k[len(prefix):]}"] = v
                break
        else:
            raise RuntimeError(f"unexpected weight in the InfiniSplat checkpoint: {k}")
    return out


def empty():
    """The network without weights (nothing is allocated)."""
    import torch._dynamo  # noqa: F401 - torch 2.8 cannot import it lazily inside the "meta" context

    with torch.device("meta"):
        return InfiniSplat()


def load(path, device):
    """The network with ``infinisplat_lidar.ckpt`` on the device, ready for inference."""
    net = empty()
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    net.load_state_dict(checkpoint_parts(state), strict=True, assign=True)
    left = [k for k, v in list(net.named_parameters()) + list(net.named_buffers()) if v.is_meta]
    if left:
        raise RuntimeError(f"the InfiniSplat checkpoint lacks {len(left)} weights, e.g. {left[:3]}")
    return net.to(device).eval().requires_grad_(False)


# ---------------------------------------------------------------------------------------------------- sampling

def pixel_grid(h, w, device):
    """Centres of an h x w grid as (h*w, 2) y, x in [-1, 1]."""
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h * 2 - 1
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w * 2 - 1
    return torch.stack([ys[:, None].expand(h, w), xs[None].expand(h, w)], -1).reshape(-1, 2)


def prompts(depth, valid, n=1500, seed=0, weight=None):
    """~n points of a measured depth map (H,W) as InfiniDepth's prompts: (xy in [0,1], depth).
    ``weight`` (H,W, optional) makes some regions (people) more likely to be asked."""
    ok = valid & torch.isfinite(depth) & (depth > 0)
    idx = ok.reshape(-1).nonzero()[:, 0]
    if len(idx) == 0:
        raise ValueError("no measured depth to guide the splats")
    g = torch.Generator(device="cpu").manual_seed(seed)
    h, w = depth.shape
    if len(idx) > n:
        # exponential races: a weighted sample without replacement; every pixel has its own number, so the frames
        # of a video are asked at the same points
        e = -torch.log(torch.rand(h * w, generator=g).clamp_min(1e-12)).to(depth.device)[idx]
        if weight is not None:
            e = e / weight.reshape(-1)[idx].clamp_min(1e-6)
        idx = idx[torch.topk(e, n, largest=False).indices.sort().values]
    xy = torch.stack([(idx % w + 0.5) / w, (torch.div(idx, w, rounding_mode="floor") + 0.5) / h], -1).float()
    return xy, depth.reshape(-1)[idx].float()


def _sobel(image):
    gray = (image * image.new_tensor([0.299, 0.587, 0.114]).view(3, 1, 1)).sum(0)[None, None]
    kx = image.new_tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]])[None, None] / 8
    p = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    return torch.sqrt(F.conv2d(p, kx) ** 2 + F.conv2d(p, kx.transpose(-1, -2)) ** 2 + 1e-12)[0, 0]


def _quantile(x, q):
    """torch.quantile without its limit on the number of values."""
    x = x.float()
    if len(x) > 8_000_000:
        x = x[:: len(x) // 8_000_000 + 1]
    return torch.quantile(x, q)


def _faces(h, w, device):
    i = torch.arange(h * w, device=device).reshape(h, w)
    return torch.cat([torch.stack([i[:-1, :-1], i[1:, :-1], i[:-1, 1:]], -1).reshape(-1, 3),
                      torch.stack([i[1:, 1:], i[:-1, 1:], i[1:, :-1]], -1).reshape(-1, 3)])


def surface_samples(depth, image, fx, fy, cx, cy, budget, ratio=1.05, ratio_far=1.10):
    """Points of the picture to turn into splats: InfiniSplat's own rule. 65 % are pixels (the best of every
    2 x 2 block, then the most detailed ones), the rest fall inside the depth map's triangles in proportion to
    their real area, so surfaces seen at a slant get as many splats as those facing the camera. Triangles
    across a depth edge are left out: no splats are stretched between a person and what is behind.

    depth (H,W), image (3,H,W) at the same size -> (yx (N,2) in [-1,1], area (N,) m2, kind (N,), depth (N,))."""
    h, w = depth.shape
    dev = depth.device
    ok = torch.isfinite(depth) & (depth > 0)
    jj = torch.arange(w, device=dev, dtype=torch.float32)[None].expand(h, w)
    ii = torch.arange(h, device=dev, dtype=torch.float32)[:, None].expand(h, w)
    verts = torch.stack([(jj - cx) / fx * depth, (ii - cy) / fy * depth, depth], -1).reshape(-1, 3)
    faces = _faces(h, w, dev)
    z = depth.reshape(-1)[faces]
    zmin, zmax, zmean = z.amin(1), z.amax(1), z.mean(1)
    alpha = (torch.log10(zmean.clamp(min=1.0)) / 2).clamp(0, 1)
    keep = (zmin > 0) & (zmax / zmin.clamp(min=1e-9) < ratio + (ratio_far - ratio) * alpha)
    faces, zmean = faces[keep], zmean[keep]
    del z, zmin, zmax, alpha, keep
    if len(faces) == 0:
        raise ValueError("the depth map has no continuous surface")
    used = torch.zeros(h * w, dtype=torch.bool, device=dev)
    used[faces.reshape(-1)] = True
    valid = used.reshape(h, w) & ok
    n_valid = int(valid.sum())

    med = depth[valid].median()
    grad = _sobel(image)
    grad = (grad / _quantile(grad[valid], 0.9).clamp_min(1e-6)).clamp(0, 1)
    near = (med.clamp_min(1e-6) / depth.clamp(min=1e-6)).clamp(0, 4) / 4
    score = torch.where(valid, 0.7 * grad + 0.3 * near, depth.new_tensor(float("-inf")))

    # one pixel per 2 x 2 block (the best scored; ties go to the first one)
    hp, wp = h + h % 2, w + w % 2
    blocks = F.pad(score[None, None], (0, wp - w, 0, hp - h), value=float("-inf"))[0, 0]
    blocks = blocks.reshape(hp // 2, 2, wp // 2, 2).permute(0, 2, 1, 3).reshape(-1, 4)
    best, k = blocks.max(1)
    c = torch.isfinite(best).nonzero()[:, 0]
    k = k[c]
    scaffold = (torch.div(c, wp // 2, rounding_mode="floor") * 2 + torch.div(k, 2, rounding_mode="floor")) * w \
        + (c % (wp // 2)) * 2 + k % 2
    target = min(max(len(scaffold), round(budget * 0.65)), n_valid, budget)
    flat = score.reshape(-1)
    if len(scaffold) > target:
        scaffold = scaffold[torch.topk(flat[scaffold], target).indices]
    rest = flat.clone()
    rest[scaffold] = float("-inf")
    k = min(target - len(scaffold), int(torch.isfinite(rest).sum()))
    picked = torch.cat([scaffold, torch.topk(rest, k).indices]) if k > 0 else scaffold
    row, col = torch.div(picked, w, rounding_mode="floor").float(), (picked % w).float()
    d = depth.reshape(-1)[picked]
    area = d * d / max(fx * fy, 1e-6)
    kind = torch.zeros(len(picked), dtype=torch.long, device=dev)
    left = budget - len(picked)
    if left > 0:
        a, b, c = (verts[faces[:, i]] for i in range(3))
        areas = 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=-1)
        weights = torch.nan_to_num(areas * (zmean / med.clamp_min(1e-6)).clamp(0.25, 4), nan=0.0, posinf=0.0)
        cdf = torch.cumsum(weights.double(), 0)
        cdf = cdf / cdf[-1]
        pos = (torch.arange(left, device=dev, dtype=torch.float64) + 0.5) / left
        tri = torch.searchsorted(cdf, pos).clamp(max=len(faces) - 1)     # sorted: samples of a face are together
        count = torch.bincount(tri, minlength=len(faces))
        first = torch.cumsum(count, 0) - count
        nth = (torch.arange(left, device=dev) - first[tri]).double() + 1
        u, v = torch.frac(0.5 + nth * ((math.sqrt(5) - 1) / 2)), torch.frac(0.5 + nth * (math.sqrt(2) - 1))
        over = u + v > 1
        u, v = torch.where(over, 1 - u, u).float(), torch.where(over, 1 - v, v).float()
        f = faces[tri]
        fr, fc = torch.div(f, w, rounding_mode="floor").float(), (f % w).float()
        wts = torch.stack([1 - u - v, u, v], -1)
        row, col = torch.cat([row, (fr * wts).sum(-1)]), torch.cat([col, (fc * wts).sum(-1)])
        d = torch.cat([d, (depth.reshape(-1)[f] * wts).sum(-1)])
        area = torch.cat([area, areas[tri] / count[tri].float().clamp_min(1)])
        kind = torch.cat([kind, torch.ones(left, dtype=torch.long, device=dev)])
    yx = torch.stack([(row + 0.5) / h * 2 - 1, (col + 0.5) / w * 2 - 1], -1)
    return yx, area, kind, d


# ------------------------------------------------------------------------------------------ Gaussians in metres

def _inv_softplus(x):
    return torch.where(x > 20.0, x, torch.log(torch.expm1(x.clamp(min=1e-6))))


def _logit(x):
    x = x.clamp(1e-6, 1 - 1e-6)
    return torch.log(x / (1 - x))


def nearest(depth):
    """The nearest depth of a set of samples, ignoring the 0.05 % closest ones (stray pixels)."""
    return _quantile(depth, 0.0005).clamp_min(1e-6)


def placed(depth, near):
    """Where the network's own rule puts a surface at ``depth``: far things end at 100 times the nearest one."""
    d = (depth / near).clamp(1e-3, MAX_REL_DEPTH)
    return near / (1.0 / d + 1e-3)


def compose(raw, yx, depth, rgb, fx, fy, size, area=None, kind=None, near=None):
    """The network's raw numbers -> Gaussians in the camera's frame (OpenCV, the depth's unit).

    raw (N,14), yx (N,2) in [-1,1], depth (N,), rgb (N,3) sRGB in [0,1]; fx, fy and size = (H, W) in pixels of the
    grid the samples come from (principal point at its centre). ``near``: the nearest depth that sets the
    internal scale (a video uses one for the whole clip). -> means (N,3), cov (N,3,3), rgb (N,3), opacity (N,)."""
    h, w = size
    near = nearest(depth) if near is None else near
    factor = 1.0 / near
    d = (depth * factor).clamp(1e-3, MAX_REL_DEPTH)
    inv = 1.0 / d
    base = d * (2.0 / math.sqrt(h * w))
    if area is not None and kind is not None:
        s = torch.sqrt(area.clamp(min=1e-12)) * factor * math.sqrt((2 * fx / w) * (2 * fy / h))
        base = torch.where(kind == VERTEX, base, s)
    inv2 = F.softplus(_inv_softplus(inv) + 0.001 * raw[:, 2])
    z = 1.0 / (inv2 + 1e-3)
    ndc = torch.stack([z * (yx[:, 1] + 0.001 * raw[:, 0]), z * (yx[:, 0] + 0.001 * raw[:, 1]), z], -1)
    # sizes: 0 to 4 times the base size, 1 time when the network says nothing
    grow = 4.0 * torch.sigmoid(raw[:, 3:6] * (4.0 / 3.0) + math.log(1 / 3))
    scales = (base * inv / inv2.clamp(min=1e-6))[:, None] * grow
    q = raw[:, 6:10].clone()
    q[:, 0] += 1.0
    to_cam = raw.new_tensor([w / (2.0 * fx), h / (2.0 * fy), 1.0]) / factor
    a = to_cam[:, None] * quat_to_matrix(q) * scales[:, None, :]
    return (ndc * to_cam, a @ a.transpose(-1, -2), torch.sigmoid(_logit(rgb.clamp(0.01, 0.99)) + 0.1 * raw[:, 10:13]),
            torch.sigmoid(raw[:, 13]))


# ------------------------------------------------------------------------------------------------ small algebra

def quat_to_matrix(q):
    """(N,4) w, x, y, z (any length) -> (N,3,3)."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def matrix_to_quat(m):
    """(N,3,3) rotations -> (N,4) w, x, y, z with w >= 0 (the numerically best of the four formulas)."""
    m00, m11, m22 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    q2 = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1)
    a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    d, e, f = m[:, 1, 0] + m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] + m[:, 1, 2]
    cand = torch.stack([torch.stack([q2[:, 0], a, b, c], -1), torch.stack([a, q2[:, 1], d, e], -1),
                        torch.stack([b, d, q2[:, 2], f], -1), torch.stack([c, e, f, q2[:, 3]], -1)], 1)
    q = cand[torch.arange(len(m), device=m.device), q2.argmax(-1)]
    q = F.normalize(q, dim=-1)
    return torch.where(q[:, :1] < 0, -q, q)


def eigh3(cov, sweeps=6):
    """Eigenvalues (descending) and right-handed eigenvectors (columns) of (N,3,3) symmetric matrices by cyclic
    Jacobi rotations: elementwise operations only, much faster on the GPU than a batched LAPACK call."""
    a = 0.5 * (cov + cov.transpose(-1, -2)).double()
    v = torch.eye(3, dtype=a.dtype, device=a.device).expand_as(a).clone()
    for _ in range(sweeps):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq, d = a[:, p, q], a[:, q, q] - a[:, p, p]
            small = apq.abs() <= 1e-300 + 1e-17 * (a[:, p, p].abs() + a[:, q, q].abs())
            theta = d / (2 * torch.where(small, torch.ones_like(apq), apq))
            t = torch.where(theta >= 0, 1.0, -1.0) / (theta.abs() + torch.sqrt(theta * theta + 1))
            t = torch.where(small, torch.zeros_like(t), t)
            c = 1 / torch.sqrt(t * t + 1)
            s = t * c
            for m in (a, v):                    # columns p and q
                mp, mq = m[:, :, p].clone(), m[:, :, q].clone()
                m[:, :, p], m[:, :, q] = c[:, None] * mp - s[:, None] * mq, s[:, None] * mp + c[:, None] * mq
            ap, aq = a[:, p].clone(), a[:, q].clone()
            a[:, p], a[:, q] = c[:, None] * ap - s[:, None] * aq, s[:, None] * ap + c[:, None] * aq
    val = torch.diagonal(a, dim1=-2, dim2=-1)
    val, order = val.sort(-1, descending=True)
    v = torch.gather(v, 2, order[:, None].expand(-1, 3, 3))
    det = torch.linalg.cross(v[:, :, 0], v[:, :, 1])
    v = torch.stack([v[:, :, 0], v[:, :, 1], det], -1)          # right-handed by construction
    return val, v


def cov_to_scale_quat(cov, floor=1e-7, chunk=1_000_000):
    """Covariances -> sizes (N,3, descending) and rotations (N,4 w,x,y,z), as splat files store them."""
    s, q = [], []
    for k in range(0, len(cov), chunk):
        val, vec = eigh3(cov[k:k + chunk])
        s.append(val.clamp(min=floor * floor).sqrt().float())
        q.append(matrix_to_quat(vec).float())
    return torch.cat(s), torch.cat(q)
