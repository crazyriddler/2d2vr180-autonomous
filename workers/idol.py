# Adapted from speridlabs/idol-sdk @ 568a9621df49ef470eff92a4d971ed350fdc8d83 (idol/models/layers.py, dit.py and decoder.py, sampler.py,
# camera.py, gaussian.py, preprocess.py). Apache License 2.0: workers/LICENSE-idol.txt
# Changed for 2D2VR: one file; dictionaries instead of tensordict; half precision only where it is asked for; the weights are read one
# tensor at a time; no compilation and no flash-attn; the splats come out as plain tensors. tests/upstream compares it with the original.
#
# The denoiser carries this notice there:
#   Adapted from https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_wan.py
#   Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved. Licensed under the Apache License, Version 2.0.
"""Idol (SperidLabs, October 2026): one picture of a thing becomes the whole thing as Gaussian splats.

A denoiser turns noise into a description of the object (8192 tokens) and into the camera that took the picture, looking at the
picture through DINOv3 and the encoder of FLUX.2. An octree decoder scatters points on the object, and a second decoder turns each
of them into 32 splats.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FEWEST, MOST = 32_768, 1_048_576            # splats that it can make, 32 for each point
ROOM = 1.7                                  # the picture's side over the object's, for photographs (1.2 for renders)
SIDE = 1024                                 # pixels of the picture that the encoders see
DENOISER = dict(q_token_length=8192, in_channels=16, cam_channels=5, model_channels=1024, cond_channels=1280, cond2_channels=128,
                num_blocks=24, num_refiner_blocks=2, num_heads=16)
OCTREE = dict(model_channels=1024, cond_channels=16, num_blocks=4, num_heads=16)
LEVEL = 8                                   # the octree's: 256 cells to a side
SPLATS = dict(in_channels=3, model_channels=1024, cond_channels=16, num_blocks=16, num_heads=16)
EACH, SPREAD, KERNEL, SCALE_BIAS, OPACITY_BIAS, TURN = 32, 1.5, 0.0009, 0.004, 0.1, 0.1


def attention(q, k, v):
    """(N,L,H,C) each → (N,L,H,C)"""
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


class LayerNorm32(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


class MultiHeadRMSNorm(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x):
        return (F.normalize(x.float(), dim=-1) * self.gamma * self.scale).to(x.dtype)


class FeedForwardNet(nn.Module):
    def __init__(self, channels, ratio=4):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(channels, channels * ratio), nn.GELU(approximate="tanh"), nn.Linear(channels * ratio, channels))

    def forward(self, x):
        return self.mlp(x)


class MLP(nn.Module):
    def __init__(self, channels, inner, out, layers):
        super().__init__()
        steps = []
        for i in range(layers - 1):
            steps += [nn.Linear(inner if i else channels, inner), nn.GELU(approximate="tanh")]
        self.mlp = nn.Sequential(*steps, nn.Linear(inner, out))

    def forward(self, x):
        return self.mlp(x)


# ------------------------------------------------------------------------------------- positions, times and levels as vectors

def waves(x, freqs, turn, channels):
    """(N,3) → (N,channels): sines and cosines of every coordinate, one coordinate after the other; zeros where they do not reach."""
    angle = x[..., None] * freqs.to(x.device) * turn        # in this order: the highest frequencies feel the rounding
    out = torch.cat([angle.sin(), angle.cos()], -1).flatten(1)
    return F.pad(out, (0, channels - out.shape[1]))


def token_waves(x, channels, octaves=16):
    """The positions of the denoiser's tokens."""
    n = channels // 6
    extra = torch.arange(max(0, n - octaves), dtype=torch.float32) / max(1, n - octaves) * octaves
    freqs = 2 ** torch.cat([torch.arange(octaves, dtype=torch.float32), extra])[:n]
    return waves(x.float(), freqs, 2 * torch.pi, channels)


def point_waves(x, channels, octaves=10.0):
    """The points that the decoders are asked about."""
    return waves(x.float(), 2 ** torch.linspace(0, octaves, channels // 6), torch.pi, channels)


class SinusoidalEmbedder(nn.Module):
    def __init__(self, hidden, size=256, period=10000, turns=False):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(size, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.half, self.period, self.turns = size // 2, period, turns

    def forward(self, t):
        freqs = torch.exp(-math.log(self.period) * torch.arange(self.half, dtype=torch.float32, device=t.device) / self.half)
        a = t[:, None].float() * freqs * (2 * torch.pi if self.turns else 1)
        return self.mlp(torch.cat([a.cos(), a.sin()], -1))


class RePo3DRotaryEmbedding(nn.Module):
    """Learned rotary positions: what a token is decides where it is, for every head."""

    def __init__(self, channels, num_heads, ratio=0.125, max_freq=16.0):
        super().__init__()
        self.num_heads, hidden, head = num_heads, int(channels * ratio), channels // num_heads
        self.norm = LayerNorm32(channels)
        self.gate_map, self.content_map = (nn.Linear(channels, hidden, bias=False) for _ in range(2))
        self.final_map = nn.Linear(hidden, 3 * num_heads, bias=False)
        part = 2 * (head // 6)
        for i, d in enumerate((part, part, head - 2 * part)):
            setattr(self, f"freqs_{i}", nn.Parameter(torch.linspace(1.0, max_freq, d // 2)))

    def forward(self, x):
        h = self.norm(x.float())
        where = self.final_map(F.silu(self.gate_map(h)) * self.content_map(h)).unflatten(-1, (self.num_heads, 3))
        angle = torch.cat([where[..., i, None] * getattr(self, f"freqs_{i}") for i in range(3)], -1) * torch.pi
        return angle.cos(), angle.sin()


def turned(x, rope):
    """x (B,L,H,D) with every pair of channels turned by the angles."""
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = rope
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2).type_as(x)


# ---------------------------------------------------------------------------------------------------------- transformer blocks

class RopeMultiHeadAttention(nn.Module):
    def __init__(self, channels, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv, self.out = nn.Linear(channels, channels * 3), nn.Linear(channels, channels)
        self.q_norm, self.k_norm = (MultiHeadRMSNorm(channels // num_heads, num_heads) for _ in range(2))

    def forward(self, x, rope):
        q, k, v = self.qkv(x).unflatten(-1, (3, self.num_heads, -1)).unbind(2)
        return self.out(attention(self.q_norm(turned(q, rope)), self.k_norm(turned(k, rope)), v).flatten(2))


class MultiHeadAttention(nn.Module):
    def __init__(self, channels, num_heads, context=None):
        super().__init__()
        self.num_heads, self.cross = num_heads, context is not None
        if self.cross:
            self.to_q, self.to_kv = nn.Linear(channels, channels), nn.Linear(context, channels * 2)
        else:
            self.to_qkv = nn.Linear(channels, channels * 3)
        self.q_rms_norm, self.k_rms_norm = (MultiHeadRMSNorm(channels // num_heads, num_heads) for _ in range(2))
        self.to_out = nn.Linear(channels, channels)

    def forward(self, x, context=None):
        if self.cross:
            q = self.to_q(x).unflatten(-1, (self.num_heads, -1))
            k, v = self.to_kv(context).unflatten(-1, (2, self.num_heads, -1)).unbind(2)
        else:
            q, k, v = self.to_qkv(x).unflatten(-1, (3, self.num_heads, -1)).unbind(2)
        return self.to_out(attention(self.q_rms_norm(q), self.k_rms_norm(k), v).flatten(2))


def modulated(x, mod, first, first_norm, second, second_norm):
    """x after a block of two halves, each told the time or the level by a shift, a scale and a gate."""
    shift1, scale1, gate1, shift2, scale2, gate2 = mod[:, None].chunk(6, dim=-1)
    x = x + first(first_norm(x) * (1 + scale1) + shift1) * gate1
    return x + second(second_norm(x) * (1 + scale2) + shift2) * gate2


class UnifiedTransformerBlock(nn.Module):
    """The denoiser's."""

    def __init__(self, channels, num_heads, modulation=True):
        super().__init__()
        self.norm1, self.norm2 = (LayerNorm32(channels, elementwise_affine=not modulation, eps=1e-6) for _ in range(2))
        self.attn, self.mlp = RopeMultiHeadAttention(channels, num_heads), FeedForwardNet(channels)
        self.shift_table = nn.Parameter(torch.zeros(1, 6 * channels)) if modulation else None

    def forward(self, x, mod, rope):
        if self.shift_table is None:
            x = x + self.attn(self.norm1(x), rope)
            return x + self.mlp(self.norm2(x))
        return modulated(x, mod + self.shift_table.type(mod.dtype), lambda h: self.attn(h, rope), self.norm1, self.mlp, self.norm2)


class TransformerCrossBlock(nn.Module):
    """The splat decoder's."""

    def __init__(self, channels, context, num_heads):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (LayerNorm32(channels, elementwise_affine=a, eps=1e-6) for a in (False, True, False))
        self.self_attn, self.cross_attn = MultiHeadAttention(channels, num_heads), MultiHeadAttention(channels, num_heads, context)
        self.mlp = FeedForwardNet(channels)

    def forward(self, x, context):
        x = x + self.self_attn(self.norm1(x))
        x = x + self.cross_attn(self.norm2(x), context)
        return x + self.mlp(self.norm3(x))


class ModulatedTransformerCrossOnlyBlock(nn.Module):
    """The octree decoder's."""

    def __init__(self, channels, context, num_heads):
        super().__init__()
        self.norm1, self.norm2 = (LayerNorm32(channels, elementwise_affine=False, eps=1e-6) for _ in range(2))
        self.cross_attn, self.mlp = MultiHeadAttention(channels, num_heads, context), FeedForwardNet(channels)

    def forward(self, x, mod, context):
        return modulated(x, mod, lambda h: self.cross_attn(h, context), self.norm1, self.mlp, self.norm2)


# ---------------------------------------------------------------------------------------------------------- the three networks

def halve(*blocks):
    """Half precision for the big matrices of the blocks; norms and tables stay whole."""
    for part in blocks:
        for m in part.modules():
            if isinstance(m, nn.Linear):
                m.half()


class Denoiser(nn.Module):
    """A rectified flow over the object's tokens and the picture's camera, seen together with the picture's tokens."""

    def __init__(self, q_token_length, in_channels, cam_channels, model_channels, cond_channels, cond2_channels, num_blocks,
                 num_refiner_blocks, num_heads, half=False):
        super().__init__()
        c, refiners = model_channels, range(num_refiner_blocks)
        self.shape, self.cam_channels, self.dtype = (q_token_length, in_channels), cam_channels, torch.float16 if half else torch.float32
        self.t_embedder = SinusoidalEmbedder(c)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(c, 6 * c))
        self.input_layer, self.cond_embedder, self.cond_embedder2 = (nn.Linear(n, c) for n in (in_channels, cond_channels, cond2_channels))
        self.register_buffer("pos_pe", torch.zeros(1, q_token_length, 3))
        rope = lambda count: nn.ModuleList(RePo3DRotaryEmbedding(c, num_heads) for _ in count)                          # noqa: E731
        self.noise_repo_layers, self.context_repo_layers, self.repo_layers = rope(refiners), rope(refiners), rope(range(num_blocks))
        self.noise_refiner = nn.ModuleList(UnifiedTransformerBlock(c, num_heads) for _ in refiners)
        self.context_refiner = nn.ModuleList(UnifiedTransformerBlock(c, num_heads, modulation=False) for _ in refiners)
        self.cam_refiner = MLP(cam_channels, c, c, num_refiner_blocks)
        self.blocks = nn.ModuleList(UnifiedTransformerBlock(c, num_heads) for _ in range(num_blocks))
        self.shift_table = nn.Parameter(torch.zeros(1, 2, c))
        self.out_layer, self.cam_out_layer = nn.Linear(c, in_channels), nn.Linear(c, cam_channels)
        if half:
            halve(self.blocks, self.noise_refiner, self.context_refiner)

    def forward(self, latent, camera, t, feature1, feature2):
        """latent (B,8192,16), camera (B,1,5), t (B,) from 0 to 1000, the picture's tokens (B,L,1280) and (B,L,128) → both velocities."""
        time = self.t_embedder(t)
        mod = self.adaLN_modulation(time).type(self.dtype)
        x = self.input_layer(latent).type(self.dtype) + token_waves(self.pos_pe[0], self.shift_table.shape[-1]).type(self.dtype)
        seen = (self.cond_embedder(feature1) + self.cond_embedder2(feature2)).type(self.dtype)
        for rope, block in zip(self.noise_repo_layers, self.noise_refiner):
            x = block(x, mod, rope(x))
        for rope, block in zip(self.context_repo_layers, self.context_refiner):
            seen = block(seen, None, rope(seen))
        h = torch.cat([x, seen, self.cam_refiner(camera).type(self.dtype)], 1)
        for rope, block in zip(self.repo_layers, self.blocks):
            h = block(h, mod, rope(h))
        shift, scale = (self.shift_table + time[:, None]).chunk(2, dim=1)
        last = lambda part: F.layer_norm(part.float(), part.shape[-1:]) * (1 + scale) + shift                           # noqa: E731
        return self.out_layer(last(h[:, :latent.shape[1]])), self.cam_out_layer(last(h[:, -camera.shape[1]:]))


class Octree(nn.Module):
    """How the points of a cell split among its eight children."""

    def __init__(self, model_channels, cond_channels, num_blocks, num_heads, half=False):
        super().__init__()
        self.dtype = torch.float16 if half else torch.float32
        self.in_proj, self.input_layer = nn.Linear(3, model_channels), nn.Linear(model_channels, model_channels)
        self.l_embedder = SinusoidalEmbedder(model_channels, period=1024, turns=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_channels, 6 * model_channels))
        self.blocks = nn.ModuleList(ModulatedTransformerCrossOnlyBlock(model_channels, cond_channels, num_heads) for _ in range(num_blocks))
        self.out_proj = nn.Linear(model_channels, 8)
        if half:
            halve(self.blocks)

    def forward(self, x, cells, latent):
        """x (L,3): centres of cells, 0…1; cells: how many there are to a side → (L,8)"""
        h = self.input_layer(self.in_proj(x) + point_waves(x, self.in_proj.out_features))[None].type(self.dtype)
        mod = self.adaLN_modulation(self.l_embedder(x.new_tensor([float(cells)]))).type(self.dtype)
        for block in self.blocks:
            h = block(h, mod, latent.type(self.dtype))
        return self.out_proj(F.layer_norm(h.float(), h.shape[-1:]))[0]

    def scatter(self, latent, count, chance=None):
        """count points on the object, 0…1, by going down the octree → (count,3)"""
        device = latent.device
        corner = torch.tensor([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)], device=device)
        cells, points = torch.zeros(1, 3, dtype=torch.long, device=device), torch.tensor([count], device=device)
        for level in range(1, LEVEL + 1):
            share = torch.softmax(self((cells + 0.5) / 2 ** (level - 1), 2 ** level, latent), -1)
            points = split(share, points, chance).flatten()
            cells = (cells[:, None] * 2 + corner).flatten(0, 1)[points > 0]
            points = points[points > 0]
        cells = cells.repeat_interleave(points, 0)
        return (cells + torch.rand(cells.shape, device=device, generator=chance)) / 2 ** LEVEL


def split(share, points, chance=None):
    """points (N,) of every cell shared out by share (N,P), as evenly as it can be done with whole points → (N,P)"""
    n, p = share.shape
    share = share.float().clamp(min=0)
    total = share.sum(1, keepdim=True)
    share = torch.where(total > 0, share / total.clamp(min=1e-30), torch.full_like(share, 1 / p))
    # the k-th point of a cell falls at (k + the cell's chance) / points, and belongs to the child whose stretch of 0…1 it is on
    edge = torch.cat([share.new_zeros(n, 1, dtype=torch.float64), share.double().cumsum(1)], 1)
    edge[:, -1] = 1
    start = torch.rand((n, 1), device=share.device, generator=chance).double()
    below = torch.minimum((edge * points[:, None] - start).ceil().long().clamp(min=0), points[:, None])
    below[:, -1] = points
    return below.diff(dim=1)


class Splats(nn.Module):
    """Every point becomes 32 splats."""

    PARTS = (("xyz", 3), ("colour", 3), ("scale", 3), ("turn", 4), ("opacity", 1), ("spread", 1))

    def __init__(self, in_channels, model_channels, cond_channels, num_blocks, num_heads, half=False):
        super().__init__()
        self.dtype = torch.float16 if half else torch.float32
        self.in_proj, self.input_layer = nn.Linear(in_channels, model_channels), nn.Linear(model_channels, model_channels)
        self.blocks = nn.ModuleList(TransformerCrossBlock(model_channels, cond_channels, num_heads) for _ in range(num_blocks))
        self.out_proj = nn.Linear(model_channels, EACH * sum(n for _, n in self.PARTS))
        self.register_buffer("points_offset_perturbation", torch.zeros(EACH, 3))
        self.register_buffer("base_offset_scale", torch.zeros(()))
        if half:
            halve(self.blocks)

    def forward(self, points, latent):
        """points (L,3), 0…1 → the splats: "means" -0.5…0.5 with z up, "scales", "quats" (w first), "opacity", "colors" 0…1"""
        h = self.input_layer(self.in_proj(points) + point_waves(points, self.in_proj.out_features))[None].type(self.dtype)
        for block in self.blocks:
            h = block(h, latent.type(self.dtype))
        out = self.out_proj(F.layer_norm(h.float(), h.shape[-1:]))[0].split([EACH * n for _, n in self.PARTS], -1)
        part = {k: v.unflatten(-1, (EACH, n)) for v, (k, n) in zip(out, self.PARTS)}
        away = torch.tanh(part["xyz"] + self.points_offset_perturbation) * 0.5 * SPREAD * F.softplus(part["spread"] + self.base_offset_scale)
        size = F.softplus(part["scale"] + math.log(math.expm1(SCALE_BIAS)))
        turn = part["turn"] * TURN + out[0].new_tensor([1.0, 0, 0, 0])
        made = {"means": away + points[:, None] - 0.5, "scales": (size ** 2 + KERNEL ** 2).sqrt(), "quats": F.normalize(turn, dim=-1),
                "opacity": torch.sigmoid(part["opacity"] + math.log(OPACITY_BIAS / (1 - OPACITY_BIAS)))[..., 0],
                "colors": (part["colour"] * 0.28209479177387814 + 0.5).clamp(0, 1)}
        return {k: v.flatten(0, 1) for k, v in made.items()}


# --------------------------------------------------------------------------------------------------------------- how it is used

def network(kind, args, path, device, half):
    """One of the three networks with its weights, ready."""
    from tensor_file import TensorFile

    with torch.device(device):
        net = kind(**args, half=half)
    file, own = TensorFile(path), net.state_dict()
    if set(own) != set(file.keys()):
        raise KeyError(f"{path}: its tensors are not those of {kind.__name__}: {sorted(set(own) ^ set(file.keys()))[:4]}")
    with torch.no_grad():
        for name, tensor in own.items():
            tensor.copy_(file.get(name))
    return net.eval().requires_grad_(False)


def encoders(dino_path, vae_path, device, dtype):
    """DINOv3 ViT-H+ and the encoder of FLUX.2 (their code is TripoSplat's), ready."""
    from triposplat_model import DinoV3ViT, Flux2VAEEncoder

    with torch.device(device):
        dino, vae = DinoV3ViT(), Flux2VAEEncoder()
    dino.load_safetensors(str(dino_path))
    vae.load_safetensors(str(vae_path))
    vae.bn.eps = 1e-4                                       # as the autoencoder's own settings say
    whole = dino.rope.inv_freq
    dino, vae = (net.to(dtype=dtype).eval().requires_grad_(False) for net in (dino, vae))
    dino.rope.inv_freq = whole                              # the positions are not rounded, as in transformers
    return dino, vae


def framed(rgba, room=ROOM, side=SIDE):
    """The picture that the encoders see: the subject in the middle of a black square → PIL RGB. rgba (H,W,4) uint8"""
    import numpy as np
    from PIL import Image, ImageFilter

    image = Image.fromarray(rgba)
    image.putalpha(image.getchannel(3).filter(ImageFilter.MinFilter(3)))            # no rim of the background's colour
    ys, xs = np.nonzero(np.array(image.getchannel(3)))
    if not len(xs):
        raise ValueError("nothing is left of the subject")
    cx, cy, half = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, max(xs.max() - xs.min(), ys.max() - ys.min(), 1) / 2 * room
    image = image.crop([int(cx - half), int(cy - half), int(cx + half), int(cy + half)]).resize((side, side), Image.LANCZOS)
    black = Image.new("RGB", (side, side))
    black.paste(image, mask=image.getchannel(3))
    return black


def seen_by(picture, dino, vae, chance=None):
    """What both encoders say of the picture (PIL) → (feature1, feature2)"""
    import numpy as np

    weight = next(dino.parameters())
    x = torch.from_numpy(np.array(picture)).to(weight.device).permute(2, 0, 1)[None].float() / 255
    mean, std = (x.new_tensor(v).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    with torch.no_grad():
        first = dino(pixel_values=((x - mean) / std).to(weight.dtype)).float()
        second = vae.encode(x.to(next(vae.parameters()).dtype) * 2 - 1, deterministic=False, generator=chance)
    # DINOv3 has five tokens more: they stand for the whole picture
    return F.layer_norm(first, first.shape[-1:]), F.pad(second.float(), (0, 0, 5, 0))


@torch.no_grad()
def imagine(net, seen, steps=50, guidance=3.0, shift=3.0, chance=None, tick=lambda i, n: None):
    """From noise to an object → its tokens (1,8192,16) and what it takes for the picture's camera (5,)"""
    device = seen[0].device
    latent = torch.randn(1, *net.shape, device=device, generator=chance)
    camera = torch.randn(1, 1, net.cam_channels, device=device, generator=chance)
    both = [torch.cat([s, torch.zeros_like(s)]) for s in seen]                      # with the picture, and without
    times = [shift * t / (1 + (shift - 1) * t) for t in (1 - i / steps for i in range(steps + 1))]
    for i, (t, after) in enumerate(zip(times, times[1:])):
        moves = net(latent.expand(2, -1, -1), camera.expand(2, -1, -1), torch.full((2,), 1000 * t, device=device), *both)
        latent, camera = (x - ((1 + guidance) * v[:1] - guidance * v[1:]) * (t - after) for x, v in zip((latent, camera), moves))
        tick(i + 1, steps)
    return latent, camera[0, 0]


def camera_of(camera):
    """The imagined camera: the direction from the object to it (yaw, pitch: degrees, z up, yaw from x to y), its distance and its
    field of view in degrees."""
    direction, near, wide = F.normalize(camera[:3].float(), dim=0), float(camera[3]), float(camera[4])
    x, y, z = direction.tolist()
    distance = 1000.0 if near < 1e-3 else 1 / near                                  # so far away that the lines are parallel
    return {"yaw": math.degrees(math.atan2(y, x)), "pitch": math.degrees(math.asin(max(-1.0, min(1.0, z)))), "distance": distance,
            "fov": math.degrees(2 * math.atan(wide / distance))}
