"""4DAnyone on a home graphics card: from one video of a person, synchronised videos from cameras placed around them.

The network, its weights and its arithmetic are the ones its authors released (github.com/ant-research/4DAnyone,
Apache-2.0; the pinned package ``fdanyone`` supplies the modules). What changes is how the work is laid out. Upstream
keeps the whole network (12.3 GB) and full-size copies of eight videos' worth of tokens on the card and needs 24 GB.
Here:
- blocks that do not fit wait in system RAM and are copied in when their turn comes (a copy is about 1 % of the time
  a block works);
- a block handles one video, or a few instants, at a time and updates the tokens where they are. Videos only meet in
  the multi-view attention, where every instant is separate, so the result is the same;
- the skeleton features are kept before their last projection (256 numbers a token instead of 3072);
- the autoencoder hands over its frames as it makes them, and can work on parts of the picture on smaller cards.
tests/engines/test_views_net.py compares each of these with the released code.
"""

import json
import math

VIEWS_PER_GROUP = 6     # videos the network draws together
FRAMES = 121            # length of a clip: what the network was trained on
HEIGHT, WIDTH = 1280, 704
STEPS = 4               # with the 4-step adapter
SHIFT = 5.0
TOKENS = 8192           # tokens handled at once where every token is separate


# ------------------------------------------------------------------------------------------------------ the weights

class TensorFile:
    """A .safetensors file read one tensor at a time. Mapping it into memory, as is usual, makes Windows set its whole
    size (12 GB) aside in the page file, and home computers run out of it."""

    TYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64", "I64": "int64", "I32": "int32",
             "U8": "uint8", "BOOL": "bool"}

    def __init__(self, path):
        self.file = open(path, "rb")
        size = int.from_bytes(self.file.read(8), "little")
        self.items = json.loads(self.file.read(size))
        self.notes = self.items.pop("__metadata__", None) or {}
        self.start = 8 + size

    def keys(self):
        return self.items.keys()

    def shape(self, name):
        return self.items[name]["shape"]

    def get(self, name):
        import torch

        item = self.items[name]
        dtype, (a, b) = getattr(torch, self.TYPES[item["dtype"]]), item["data_offsets"]
        if a == b:
            return torch.empty(item["shape"], dtype=dtype)
        data = bytearray(b - a)
        self.file.seek(self.start + a)
        if self.file.readinto(data) != b - a:
            raise OSError(f"{self.file.name} is cut short; download it again")
        return torch.frombuffer(data, dtype=dtype).view(item["shape"])


class Weights:
    """The released tensors by name, with the 4-step adapter added (one tensor at a time, in float32)."""

    def __init__(self, checkpoint, adapter=None):
        self.base = TensorFile(checkpoint)
        self.names = set(self.base.keys())
        self.adapter, self.extra, self.used = None, {}, set()
        if adapter:
            done = sorted(k for k in self.base.notes if k.startswith("4danyone.") and "lora" in k)
            if done:
                raise ValueError(f"this checkpoint already contains a 4-step adapter ({', '.join(done)})")
            self.adapter = TensorFile(adapter)
            self.extra = adapter_targets(self.names, self.adapter.keys())

    def get(self, name, device, torch):
        base = self.base.get(name).to(device)
        for key in self.extra.get(name, ()):
            merged = base.to(torch.float32, copy=True)
            delta = self.adapter.get(key).to(device).float()
            if ".lora_down." in key:
                merged.addmm_(self.adapter.get(key.replace(".lora_down.", ".lora_up.")).to(device).float(), delta)
            else:
                merged.add_(delta)
            base = merged.to(base.dtype)
        self.used.add(name)
        return base

    def check_adapter_used(self):
        left = sorted(set(self.extra) - self.used)
        if left:
            raise ValueError(f"parts of the 4-step adapter were not applied: {', '.join(left[:4])}")


def adapter_targets(names, keys):
    """What the adapter changes: {tensor of the checkpoint: [keys of the adapter]} (of a pair up/down, the down)."""
    keys, out = set(keys), {}
    for key in sorted(keys):
        stem, target = key.removeprefix("diffusion_model."), None
        for a, b in ((".lora_down.", ".lora_up."), (".lora_up.", ".lora_down.")):
            if a in key and key.replace(a, b) not in keys:
                raise ValueError(f"the 4-step adapter lacks the pair of {key}")
        if stem.endswith(".lora_up.weight"):
            continue
        if stem.endswith(".lora_down.weight"):
            target = stem[:-len(".lora_down.weight")] + ".weight"
        elif stem.endswith(".diff_b"):
            target = stem[:-len(".diff_b")] + ".bias"
        elif stem.endswith(".diff"):
            target = stem[:-len(".diff")]
            target = target if target in names else target + ".weight"
        if target not in names:
            raise ValueError(f"the 4-step adapter changes {key}, which this checkpoint does not have")
        out.setdefault(target, []).append(key)
    return out


def load_context(path):
    """The fixed prompt, already encoded by the authors: (1, 512, 4096)."""
    return TensorFile(path).get("context")


def assign(module, name, tensor):
    """Make ``tensor`` the parameter ``name`` of ``module``."""
    import torch

    *path, leaf = name.split(".")
    for p in path:
        module = getattr(module, p)
    setattr(module, leaf, torch.nn.Parameter(tensor, requires_grad=False))


# ------------------------------------------------------------------------------------ attention, norms and positions

def attend(q, k, v, heads):
    """Attention over (batch, tokens, channels). When this PyTorch has no fused kernel for the card, the same sum is
    done in slices, so that a long clip never needs its whole attention matrix in memory."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q, k, v = (t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in (q, k, v))
    attention = torch.nn.functional.scaled_dot_product_attention
    if q.device.type != "cuda":
        out = attention(q, k, v)
    else:
        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                out = attention(q, k, v)
        except torch.OutOfMemoryError:
            raise
        except RuntimeError:
            out = sliced_attention(q, k, v)
    return out.transpose(1, 2).flatten(2)


def sliced_attention(q, k, v, budget=2**30):
    """softmax(q k') v in float32, a slice of the queries at a time and one head at a time."""
    import torch

    out = torch.empty_like(q)
    rows = max(1, budget // (4 * k.shape[-2]))
    for b in range(q.shape[0]):
        for h in range(q.shape[1]):
            key, val = k[b, h].float().T / math.sqrt(q.shape[-1]), v[b, h].float()
            for a in range(0, q.shape[2], rows):
                out[b, h, a:a + rows] = (q[b, h, a:a + rows].float() @ key).softmax(-1) @ val
    return out


def modulated(x, shift, scale, eps=1e-6):
    """LayerNorm in float32, then scaled and shifted: x (..., tokens, C)."""
    import torch

    out, scale = torch.empty_like(x), 1 + scale
    step = max(1, TOKENS // max(1, x[..., 0, 0].numel()))
    for a in range(0, x.shape[-2], step):
        part = torch.nn.functional.layer_norm(x[..., a:a + step, :].float(), x.shape[-1:], eps=eps)
        out[..., a:a + step, :] = part * scale + shift
    return out


def affine_norm(norm, x):
    """LayerNorm with weights of its own, in float32."""
    import torch

    return torch.nn.functional.layer_norm(x.float(), norm.normalized_shape, norm.weight.float(), norm.bias.float(),
                                          norm.eps).to(x.dtype)


def rms_norm_(norm, x):
    """The checkpoint's RMSNorm, in place: x (batch, tokens, C)."""
    step = max(1, TOKENS // x.shape[0])
    for a in range(0, x.shape[1], step):
        part = x[:, a:a + step]
        part.copy_(norm(part))
    return x


def rotate_(x, freqs, heads):
    """Rotary positions in float64, as released, in place: x (batch, tokens, C); freqs (tokens, 1, pairs) complex."""
    import torch

    step = max(1, TOKENS // 2 // x.shape[0])
    for a in range(0, x.shape[1], step):
        part = x[:, a:a + step]
        z = torch.view_as_complex(part.to(torch.float64).reshape(*part.shape[:2], heads, -1, 2))
        part.copy_(torch.view_as_real(z * freqs[a:a + step]).reshape(part.shape))
    return x


def self_attention(layer, h, freqs):
    """h: a list with the only reference to the tokens (batch, tokens, C), so that they can be let go early."""
    h = h.pop()
    q = rotate_(rms_norm_(layer.norm_q, layer.q(h)), freqs, layer.num_heads)
    k = rotate_(rms_norm_(layer.norm_k, layer.k(h)), freqs, layer.num_heads)
    v = layer.v(h)
    del h
    out = attend(q, k, v, layer.num_heads)
    del q, k, v
    return layer.o(out)


# ---------------------------------------------------------------------------------------------- one block, in place

def run_block(block, x, context, time_mod, spatial, multiview, shape):
    """One transformer block over the tokens x (videos, instants · rows · columns, C), changed in place."""
    videos, frames, rows, cols = shape
    here = rows * cols
    shift, scale, gate, shift_ff, scale_ff, gate_ff = (block.modulation + time_mod).chunk(6, dim=1)
    shift_mv, scale_mv, gate_mv = (block.modulation_mvs + time_mod[:, :3]).chunk(3, dim=1)

    # each video by itself
    for v in range(videos):
        out = self_attention(block.self_attn, [modulated(x[v:v + 1], shift[v:v + 1], scale[v:v + 1])], spatial)
        x[v:v + 1].add_(out.mul_(gate[v:v + 1]))
        del out

    # the same instant in every video; as many instants together as make about one video's worth of tokens
    step = max(1, frames // videos)
    for f in range(0, frames, step):
        part = x[:, f * here:(f + step) * here]
        h = [modulated(part, shift_mv, scale_mv).unflatten(1, (-1, here)).transpose(0, 1).flatten(1, 2)]
        out = self_attention(block.self_attn_mvs, h, multiview)
        part.add_(out.unflatten(1, (videos, here)).transpose(0, 1).flatten(1, 2).mul_(gate_mv))
        del out, part

    # the prompt and the feed-forward layers: token by token
    cross, (up, act, down) = block.cross_attn, block.ffn
    key, val = rms_norm_(cross.norm_k, cross.k(context)), cross.v(context)
    for v in range(videos):
        for a in range(0, x.shape[1], TOKENS):
            part = x[v:v + 1, a:a + TOKENS]
            q = rms_norm_(cross.norm_q, cross.q(affine_norm(block.norm3, part)))
            part.add_(cross.o(attend(q, key, val, cross.num_heads)))
            del q
            h = act(up(modulated(part, shift_ff[v:v + 1], scale_ff[v:v + 1])))
            part.add_(down(h).mul_(gate_ff[v:v + 1]))
            del h, part


# ----------------------------------------------------------------------------------------------------- the denoiser

class Views:
    """The 4DAnyone transformer. ``budget``: bytes of the card this process may use, weights included (None: all)."""

    def __init__(self, checkpoint, adapter, device, budget=None, dtype=None, log=print):
        import torch
        from fdanyone.vendor.diffsynth.models.wan_video_dit import (MODEL_DIM, NUM_HEADS, FourDAnyoneDiT,
                                                                    precompute_freqs_cis_3d)
        from fdanyone.vendor.diffsynth.schedulers.flow_match import FlowMatchScheduler

        self.torch, self.device, self.log = torch, torch.device(device), log
        self.dtype = dtype or torch.bfloat16
        self.item = torch.finfo(self.dtype).bits // 8
        self.dim = MODEL_DIM
        weights = Weights(checkpoint, adapter)
        with torch.device("meta"):
            net = FourDAnyoneDiT(attention_backend="sdpa").eval().requires_grad_(False)
        if set(net.state_dict()) != {k for k in weights.names if not k.startswith("pose_encoder.")}:
            raise ValueError("this is not the released 4DAnyone checkpoint")
        self.blocks, net.blocks = net.blocks, torch.nn.ModuleList()
        for name in net.state_dict():
            assign(net, name, weights.get(name, self.device, torch).to(self.dtype))
        self.net = net
        self.freqs = precompute_freqs_cis_3d(MODEL_DIM // NUM_HEADS)
        # the last projection of the skeleton encoder (see SkeletonEncoder)
        project = torch.nn.Conv3d(weights.base.shape("pose_encoder.final_proj.weight")[1], self.dim, 1,
                                  device="meta")
        for name in ("weight", "bias"):
            assign(project, name, weights.get(f"pose_encoder.final_proj.{name}", self.device, torch).to(self.dtype))
        self.project, self.project_scale = project, weights.get("pose_encoder.scale", self.device, torch).to(self.dtype)

        # the blocks: as many as fit stay on the card; the rest wait in RAM and share one place on the card
        self.layout, size = [], 0
        for name, p in self.blocks[0].state_dict().items():
            self.layout.append((name, size, p.numel(), tuple(p.shape)))
            size += p.numel()
        self.block_size, self.waiting, self.place = size, {}, None
        keep = len(self.blocks)
        if budget is not None:
            room = budget - sum(p.numel() * self.item for p in net.parameters()) - self.work_bytes()
            fit = int(room // (size * self.item))
            keep = keep if fit >= keep else max(0, fit - 1)
        for i, block in enumerate(self.blocks):
            flat = torch.empty(size, dtype=self.dtype, device=self.device)
            for name, a, n, shape in self.layout:
                flat[a:a + n].view(shape).copy_(weights.get(f"blocks.{i}.{name}", self.device, torch))
            if i < keep:
                self._fill(block, flat)
            else:
                self.waiting[i] = flat.cpu()
            del flat
        weights.check_adapter_used()
        self.scheduler = FlowMatchScheduler(shift=SHIFT, sigma_min=0.0, extra_one_step=True)
        self.scheduler.set_timesteps(STEPS, denoising_strength=1.0)
        self._tell()

    # -- the blocks: on the card, or waiting in RAM

    def _fill(self, block, flat):
        for name, a, n, shape in self.layout:
            assign(block, name, flat[a:a + n].view(shape))

    def _block(self, i):
        """Block i, with its weights on the card."""
        if i in self.waiting:
            if self.place is None:
                self.place = self.torch.empty(self.block_size, dtype=self.dtype, device=self.device)
                for j in self.waiting:
                    self._fill(self.blocks[j], self.place)
            self.place.copy_(self.waiting[i])
        return self.blocks[i]

    def _tell(self):
        n, out, gb = len(self.blocks), len(self.waiting), self.block_size * self.item / 2**30
        self.log(f"4DAnyone: {n - out} of {n} blocks on the graphics card ({(n - out) * gb:.1f} GB)"
                 + (f", {out} in system memory ({out * gb:.1f} GB)" if out else ""))

    def make_room(self, count=3):
        """Move some more blocks to RAM. False when all of them are there already."""
        here = [i for i in range(len(self.blocks)) if i not in self.waiting][-count:]
        for i in here:
            flat = self.torch.cat([self.blocks[i].get_parameter(name).detach().flatten().cpu() for name, *_ in self.layout])
            self.waiting[i] = flat
            self._fill(self.blocks[i], flat)        # lets go of the card's copy; _block() points it to the shared place
        self.place = None
        for i in self.waiting:
            self._fill(self.blocks[i], self.waiting[i])
        if here:
            self._tell()
        return bool(here)

    def work_bytes(self, videos=VIEWS_PER_GROUP + 2):
        """What a step needs besides the weights: the tokens of all the videos, the pieces in use, and a margin for
        the allocator (tests/engines/test_views_net.py measures the first two)."""
        tokens = ((FRAMES - 1) // 4 + 1) * (HEIGHT // 32) * (WIDTH // 32)
        return int(tokens * self.dim * self.item * (videos + 6.5) + 0.5 * 2**30)

    # -- one step

    def noise(self, count, seed, frames=FRAMES, height=HEIGHT, width=WIDTH):
        """What a clip starts from: (count, 48, instants, rows, columns), as released."""
        torch = self.torch
        shape = (count, self.net.patch_embedding.in_channels, (frames - 1) // 4 + 1, height // 16, width // 16)
        return torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32).to(self.dtype)

    def _positions(self, first, rows, cols):
        a, b, c = self.freqs
        shape = (first, rows, cols, -1)
        parts = [a[:first].view(first, 1, 1, -1), b[:rows].view(1, rows, 1, -1), c[:cols].view(1, 1, cols, -1)]
        return self.torch.cat([p.expand(shape) for p in parts], -1).reshape(first * rows * cols, 1, -1).to(self.device)

    def predict(self, latents, sources, context, features, no_skeleton, timestep, tick=lambda: None):
        """What the network says for one group of views.

        latents (views, 48, f, h, w); sources (1 or 5, 48, f, h, w): the filmed video and, once drawn, four reference
        views; features: the skeleton features of each view, (256, f, h/2, w/2); no_skeleton: those of an empty video,
        which the sources get."""
        torch, net = self.torch, self.net
        views, packed = latents.shape[0], 1 if sources.shape[0] == 1 else 2
        total, frames, rows, cols = views + packed, latents.shape[2], latents.shape[3] // 2, latents.shape[4] // 2
        x = torch.empty((total, frames * rows * cols, self.dim), dtype=self.dtype, device=self.device)
        for v in range(views + 1):
            one = latents[v:v + 1] if v < views else sources[:1]
            x[v] = net.patch_embedding(one.to(self.device, self.dtype))[0].flatten(1).T
        if packed == 2:         # the four references share one token grid, at half resolution
            project = net.viewpack_embedding.proj_2x
            ref = sources[1:].to(self.device, self.dtype)
            pad = [p for d in (4, 3, 2) for p in (0, -ref.shape[d] % project.kernel_size[d - 2])]
            ref = project(torch.nn.functional.pad(ref, pad, mode="replicate"))
            grid = torch.cat([torch.cat([ref[0], ref[1]], -1), torch.cat([ref[2], ref[3]], -1)], -2)
            x[-1] = grid[:, :frames, :rows, :cols].flatten(1).T
            del ref, grid
        for v in range(total):
            feature = (features[v] if v < views else no_skeleton).to(self.device, self.dtype)
            x[v].add_((self.project(feature[None]) * self.project_scale)[0].flatten(1).T)

        t = torch.cat([torch.full((views,), float(timestep)), torch.zeros(packed)]).to(self.device, self.dtype)
        time = net.time_embedding(sinusoid(net.time_embedding[0].in_features, t).to(self.dtype))
        time_mod = net.time_projection(time).unflatten(1, (6, self.dim))
        text = net.text_embedding(context.to(self.device, self.dtype))
        spatial, multiview = self._positions(frames, rows, cols), self._positions(total, rows, cols)
        for i in range(len(self.blocks)):
            run_block(self._block(i), x, text, time_mod, spatial, multiview, (total, frames, rows, cols))
            tick()

        out = []
        for v in range(views):
            shift, scale = (net.head.modulation + time[v:v + 1, None]).chunk(2, dim=1)
            y = net.head.head(modulated(x[v:v + 1], shift, scale))
            y = y.view(frames, rows, cols, 2, 2, -1).permute(5, 0, 1, 3, 2, 4)
            out.append(y.reshape(-1, frames, rows * 2, cols * 2))
        return torch.stack(out)

    def advance(self, latents, sources, context, features, no_skeleton, step, tick=lambda: None):
        """One of the steps for one group. If the card runs out of memory, more blocks move to RAM and it repeats."""
        torch, at = self.torch, self.scheduler.timesteps[step]
        while True:
            try:
                with torch.inference_mode():
                    y = self.predict(latents, sources, context, features, no_skeleton, at, tick)
                    return self.scheduler.step(y, at, latents.to(self.device, self.dtype)).cpu()
            except torch.OutOfMemoryError:
                y = None
            torch.cuda.empty_cache()
            if not self.make_room():
                raise torch.OutOfMemoryError("CUDA out of memory: the views of the person do not fit on this graphics card")
            torch.cuda.empty_cache()
            self.log("the graphics card ran out of memory: the step is repeated with more of the network in system memory")

    def denoise(self, latents, sources, context, features, no_skeleton, routes, tick=lambda: None):
        """All the steps. latents (views, ...) in RAM; features: one per view; routes: the groups of views, per step."""
        latents = latents.clone()
        for step, groups in enumerate(routes):
            for group in groups:
                index = self.torch.tensor(group)
                latents[index] = self.advance(latents[index], sources, context, [features[i] for i in group],
                                              no_skeleton, step, tick)
        return latents


def sinusoid(dim, position):
    import torch

    rate = torch.pow(10000, -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2))
    angle = torch.outer(position.to(torch.float64), rate)
    return torch.cat([torch.cos(angle), torch.sin(angle)], dim=1).to(position.dtype)


# --------------------------------------------------------------------------------------------- the skeleton encoder

class SkeletonEncoder:
    """Drawn skeletons → features, one video at a time. The last projection is left to Views, where they are used."""

    def __init__(self, checkpoint, device, dtype=None):
        import torch
        from fdanyone.vendor.diffsynth.models.wan_video_dit import MODEL_DIM
        from fdanyone.vendor.diffsynth.models.wan_video_pose_encoder import PoseEncoder

        self.torch, self.device, self.dtype = torch, torch.device(device), dtype or torch.bfloat16
        weights = Weights(checkpoint)
        with torch.device("meta"):
            net = PoseEncoder(out_dim=MODEL_DIM, in_channels=3)
        for name in net.state_dict():
            assign(net, name, weights.get(f"pose_encoder.{name}", self.device, torch).to(self.dtype))
        self.net = net.eval().requires_grad_(False)

    def __call__(self, frames):
        """frames (F, H, W, 3) uint8 → (256, f, H/32, W/32), in RAM."""
        torch = self.torch
        with torch.inference_mode():
            x = unit_range(frames, self.device, self.dtype, torch)
            return self.net.conv_layers(torch.cat([x[:, :, :1]] * self.net.temporal_prefix + [x], dim=2))[0].cpu()

    def empty(self, frames=FRAMES, height=HEIGHT, width=WIDTH):
        """The features of a video without a skeleton (all black)."""
        return self(self.torch.zeros((frames, height, width, 3), dtype=self.torch.uint8))


def unit_range(frames, device, dtype, torch):
    """(F, H, W, 3) uint8 → (1, 3, F, H, W) in -1…1."""
    return frames.to(device).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1.0).to(dtype)


# --------------------------------------------------------------------------------------------- the video autoencoder

class Autoencoder:
    """Wan 2.2's video autoencoder. It decodes the whole picture at once (about 9 GB besides the weights); on cards
    where that does not fit it goes by horizontal parts, each seeing a margin around it."""

    MARGIN = 8          # rows of latents (128 pixels) around a part

    def __init__(self, path, device, dtype=None, log=print):
        import torch
        from fdanyone.vendor.diffsynth.models.wan_video_vae import WanVideoVAE38

        self.torch, self.device, self.dtype, self.log = torch, torch.device(device), dtype or torch.bfloat16, log
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        with torch.device("meta"):
            vae = WanVideoVAE38()
        vae.load_state_dict(vae.state_dict_converter().from_civitai(state), strict=True, assign=True)
        self.net = vae.model.to(self.device, self.dtype).eval().requires_grad_(False)
        vae.materialize_normalization(device="cpu")
        self.vae, self.parts = vae, 1

    def _run(self):
        """Inference in the precision the released code uses (norms in float32, the rest in bfloat16)."""
        import contextlib

        stack = contextlib.ExitStack()
        stack.enter_context(self.torch.inference_mode())
        stack.enter_context(self.torch.autocast(self.device.type, dtype=self.dtype,
                                                enabled=self.dtype != self.torch.float32))
        return stack

    def encode(self, frames):
        """(F, H, W, 3) uint8 → (48, f, H/16, W/16), in RAM."""
        with self._run():
            return self.vae.encode_view(unit_range(frames, self.device, self.dtype, self.torch))[0].cpu()

    def decode(self, latent, until=None):
        """(48, f, h, w) → frames (F, H, W, 3) uint8, in RAM. ``until``: stop after that many frames."""
        torch = self.torch
        while True:
            try:
                return self._decode(latent, until)
            except torch.OutOfMemoryError:
                if self.parts >= 4:
                    raise
            torch.cuda.empty_cache()
            self.parts += 1
            self.log(f"the graphics card ran out of memory: decoding the picture in {self.parts} parts")

    def _decode(self, latent, until):
        torch, d = self.torch, self.net.decoder
        steps, rows, cols = latent.shape[1:]
        if until:
            steps = min(steps, (until - 1 + 3) // 4 + 1)
        with self._run():
            z = latent[None, :, :steps].to(self.device, self.dtype)
            mean, std = (t.to(z).view(1, -1, 1, 1, 1) for t in self.vae.scale)
            z = self.net.conv2(z / std + mean)
            # the start sees the whole picture (it has an attention layer)
            memory, middle = [None] * 64, []
            for i in range(steps):
                at = [0]
                h = d.conv1.forward_cached(z[:, :, i:i + 1], memory, at)
                h = d.middle[2](d.middle[1](d.middle[0](h, memory, at)), memory, at)
                middle.append(h)
            memory = None
            out = torch.empty((4 * steps - 3, rows * 16, cols * 16, 3), dtype=torch.uint8)
            for p in range(self.parts):
                a, b = rows * p // self.parts, rows * (p + 1) // self.parts
                lo, hi = max(0, a - self.MARGIN), min(rows, b + self.MARGIN)
                memory = [None] * 64
                for i in range(steps):
                    at, h = [0], middle[i][:, :, :, lo:hi]
                    for layer in d.upsamples:
                        h = layer(h, memory, at, i == 0)
                    norm, act, conv = d.head
                    h = conv.forward_cached(act(norm(h)), memory, at)[0]
                    # (12, t, h, w): two by two pixels in the channels
                    c, t, hh, ww = h.shape
                    h = h.view(3, 2, 2, t, hh, ww).permute(3, 4, 2, 5, 1, 0).reshape(t, hh * 2, ww * 2, 3)
                    h = h[:, (a - lo) * 16:(b - lo) * 16].float().clamp_(-1, 1).add_(1).mul_(127.5).to(torch.uint8)
                    first = 0 if i == 0 else 4 * i - 3
                    out[first:first + t, a * 16:b * 16] = h.cpu()
                    del h
                memory = None
        return out[:until] if until else out
