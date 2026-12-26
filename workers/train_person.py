"""Splats of a person learned from pictures all around them (2D2VR 3.0). PyTorch only: train_worker.py reads the files and
writes the result.

One set of splats serves the whole clip. They are kept in the frame in which the body is most open and the body carries
them to the others (body_motion.py), so what one frame shows helps in all of them; a photo is a clip of one frame. Every
step draws one instant as two cameras see it and lets the difference with their pictures flow back to the splats:
- the filmed picture is the truth: it decides the colours of what it shows, and the body gets corrections of its own there;
- the generated views agree with each other only roughly: each has a small correction of its colours, of its camera and of
  where it puts its details, and they weigh less where the filming camera sees.
Splats that fade away are born again next to those that do most of the work (3D Gaussian Splatting as Markov Chain Monte
Carlo, Kheradmand et al. 2024).
"""

import math
import random
import time

import torch
import torch.nn.functional as F

import hull
from body_motion import after, quaternion, small_turn
from gs_render import render, rotation

DEAD = 0.005                    # opacity under which a splat does nothing


class Camera:
    """K (3,3) and w2c (4,4), or one per frame (F,3,3), (F,4,4); frames: those whose picture can be trusted."""

    def __init__(self, K, w2c, width, height, frames, device):
        self.K, self.w2c = (torch.as_tensor(x, dtype=torch.float32, device=device) for x in (K, w2c))
        self.width, self.height, self.frames = int(width), int(height), frozenset(frames)

    def at(self, frame):
        return tuple(x if x.ndim == 2 else x[frame] for x in (self.K, self.w2c))

    def shot(self, frame, rgb=None, alpha=None):
        """As hull.py wants it."""
        K, w2c = self.at(frame)
        return {"K": K, "w2c": w2c, "width": self.width, "height": self.height, "alpha": alpha, "rgb": rgb}


class Adam:
    """Adam, one tensor at a time, in which some rows can start afresh."""

    def __init__(self):
        self.state = {}

    def step(self, name, value, lr):
        g = value.grad
        m, v, n = self.state.get(name) or (torch.zeros_like(g), torch.zeros_like(g), 0)
        n += 1
        m.lerp_(g, 0.1)
        v.lerp_(g * g, 0.001)
        with torch.no_grad():
            value -= lr / (1 - 0.9 ** n) * m / ((v / (1 - 0.999 ** n)).sqrt() + 1e-15)
        value.grad = None
        self.state[name] = m, v, n

    def forget(self, name, rows):
        if name in self.state:
            for x in self.state[name][:2]:
                x[rows] = 0


class Person:
    """The splats and everything that is learned about them."""

    TINT, FADE = 5, 10                  # frames between the values of a colour and of an opacity that change in time

    def __init__(self, start, motion):
        """start: x (N,3) in the rest frame, colours, size (N,) or (N,3) metres, opacity (N,), nodes, weights."""
        x = start["home"]
        n, self.motion, self.device = len(x), motion, x.device
        self.nodes, self.weights = start["nodes"], start["weights"]
        size = start["size"] if start["size"].ndim == 2 else start["size"][:, None].expand(n, 3)
        quats = start.get("quats")
        if quats is None:
            quats = F.normalize(torch.randn(n, 4, device=x.device), dim=1)
        o = start["opacity"].clamp(0.01, 0.99)
        self.splats = {"home": x.clone(), "quats": quats.clone(), "size": size.clamp(min=1e-5).log(),
                       "opacity": torch.log(o / (1 - o)), "colour": start["colours"].clone()}
        if motion.frames > 1:
            for name, step, shape in (("tint", self.TINT, (n, 3)), ("fade", self.FADE, (n,))):
                for k in range(self.values(step)):
                    self.splats[f"{name}{k}"] = torch.zeros(shape, device=x.device)
        for v in self.splats.values():
            v.requires_grad_(True)
        self.filmed = torch.zeros(n, device=x.device)               # how much the filming camera sees of each one

    def __len__(self):
        return len(self.nodes)

    def values(self, step):
        return (self.motion.frames - 2) // step + 2

    def around(self, name, frame, step):
        """The two values around a frame and how far it is between them."""
        k = min(frame // step, self.values(step) - 2)
        return self.splats[f"{name}{k}"], self.splats[f"{name}{k + 1}"], frame / step - k

    def between(self, name, frame, step):
        a, b, u = self.around(name, frame, step)
        return a * (1 - u) + b * u

    def place(self, frame, real):
        """Centres and turns at a frame, and the corrections of the body behind them."""
        place, turn, extra = self.motion.at(frame, real)
        return *self.motion.carry(self.splats["home"], self.splats["quats"], self.nodes, self.weights, place, turn), extra

    def opacity(self, frame):
        o = self.splats["opacity"]
        return (o + self.between("fade", frame, self.FADE) if self.motion.frames > 1 else o).sigmoid()

    def colours(self, frame):
        c = self.splats["colour"]
        return (c + self.between("tint", frame, self.TINT) if self.motion.frames > 1 else c).clamp(min=0)

    def keep(self, which):
        """Only some of the splats, or in another order."""
        self.splats = {k: v.detach()[which].requires_grad_(True) for k, v in self.splats.items()}
        self.nodes, self.weights, self.filmed = self.nodes[which], self.weights[which], self.filmed[which]


def first_splats(skin, shots, count, voxel=0.008, agree=0.88):
    """Where the splats start: on the surface that the pictures of one instant agree on, three times as close together
    where the filming camera (the first shot) sees it. skin (V,3): the body then. → x, colours, size, quats, opacity,
    and the solid."""
    block = hull.solid(skin, shots, voxel, agree)
    x, n = hull.surface(block)
    if len(x) < 100:
        raise ValueError("the outlines of the views do not agree on a body")
    placed = [hull.align(s, x, voxel) if s.get("depth") is not None else s for s in shots]
    if sum(s.get("depth") is not None for s in placed) >= 3:
        placed[0] = dict(placed[0], weight=2.0)
        y, m, hits = hull.measured(block, placed, band=max(0.03, 2.5 * voxel))
        # what no picture measures, such as the soles, comes from the outlines
        bare = nearest_distance(x, y) > 4 * voxel if len(y) else None
        if bare is not None and len(y) > 0.3 * len(x):
            x, n = torch.cat([y, x[bare]]), torch.cat([m, n[bare]])
    colours, seen = hull.paint(x, n, shots, voxel)
    filmed = hull.nearest_depth(x, shots[0], voxel)[0]
    chance = (seen > 0) * (1.0 + 2.0 * filmed)
    pick = torch.multinomial(chance, count, replacement=True)
    area = voxel ** 2 * chance.sum() / count / chance[pick]                     # each one's share of the surface
    wide = 0.6 * area.sqrt()
    a = F.normalize(torch.linalg.cross(n, torch.where(n[:, :1].abs() < 0.8, n.new_tensor([1.0, 0, 0]), n.new_tensor([0, 1.0, 0]))), dim=1)
    b = torch.linalg.cross(n, a)
    shake = (torch.rand(count, 2, device=x.device) - 0.5) * voxel
    x = x[pick] + shake[:, :1] * a[pick] + shake[:, 1:] * b[pick]
    size = torch.stack([wide, wide, 0.3 * wide], 1)
    return {"x": x, "colours": colours[pick], "size": size, "quats": facing(n[pick]),
            "opacity": torch.full((count,), 0.7, device=x.device)}, block


def nearest_distance(x, y):
    """How far each point of x (N,3) is from the nearest of y (M,3): half a gigabyte at a time at most."""
    return torch.cat([torch.cdist(part, y).amin(1) for part in x.split(max(1, 2 ** 27 // len(y)))]) if len(x) else x[:, 0]


def facing(n):
    """Turns (N,4) that take +z to the directions n (N,3)."""
    q = torch.stack([1 + n[:, 2], -n[:, 1], n[:, 0], torch.zeros_like(n[:, 0])], 1)
    q = torch.where((q[:, :1] < 1e-4), q.new_tensor([0.0, 1.0, 0.0, 0.0]), q)
    return F.normalize(q, dim=1)


def unlike(a, b):
    """1 - structural similarity of two (H,W,3) pictures around every pixel (squares of 7x7)."""
    x = torch.cat([a, b, a * a, b * b, a * b], 2).permute(2, 0, 1)[None]
    for size, pad in (((1, 7), (0, 3)), ((7, 1), (3, 0))):
        x = F.avg_pool2d(x, size, 1, pad)
    ma, mb, aa, bb, ab = x[0].unflatten(0, (5, 3))
    va, vb, both = aa - ma * ma, bb - mb * mb, ab - ma * mb
    s = (2 * ma * mb + 1e-4) * (2 * both + 9e-4) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4))
    return 1 - s.mean(0)


def nudged(w2c, p):
    """A camera turned and moved a little: p (6,), radians and metres."""
    R = rotation(small_turn(p[None, :3]))[0]
    return torch.cat([torch.cat([R @ w2c[:3, :3], (R @ w2c[:3, 3] + p[3:])[:, None]], 1), w2c[3:]])


def window(box, width, height, scale, limit, chance):
    """A piece of a picture around the person's box (top, left, bottom, right), with some margin, of at most ``limit``
    pixels once reduced ``scale`` times → top, left, height, width, all multiples of the scale."""
    top, left, bottom, right = box
    margin = (0.02 + 0.1 * chance.random()) * max(bottom - top, right - left)
    top, left = max(0, top - margin), max(0, left - margin)
    bottom, right = min(height, bottom + margin), min(width, right + margin)
    h, w, most = bottom - top, right - left, limit * scale ** 2
    if h * w > most:
        cut_w = min(w, max(math.sqrt(most), most / h))
        cut_h = min(h, most / cut_w)
        # the edges come up as often as the middle
        top += min(max(chance.uniform(-0.15, 1.15), 0), 1) * (h - cut_h)
        left += min(max(chance.uniform(-0.15, 1.15), 0), 1) * (w - cut_w)
        h, w = cut_h, cut_w
    size = [max(scale, min(int(math.ceil(v / scale)) * scale, whole // scale * scale)) for v, whole in ((h, height), (w, width))]
    start = [min(int(v / scale) * scale, whole // scale * scale - s) for v, whole, s in ((top, height, size[0]), (left, width, size[1]))]
    return start[0], start[1], size[0], size[1]


def timetable(steps, cameras, frames, seed=0, filmed=0.5):
    """For every step an instant and the cameras to look from. Camera 0 is the one that filmed."""
    chance, order, out = random.Random(seed), [], []
    for _ in range(steps):
        if not order:
            order = list(range(frames))
            chance.shuffle(order)
        frame = order.pop()
        made = [c for c in range(1, len(cameras)) if frame in cameras[c].frames]
        pick = chance.sample(made, min(2, len(made)))
        if frame in cameras[0].frames and (not pick or chance.random() < filmed):
            pick = [*pick[:1], 0]
        out.append((frame, pick))
    return out


class Trainer:
    """cameras[0] filmed the clip, the others are generated. pictures(camera, frame) → (rgb (H,W,3), outline (H,W),
    both uint8 tensors, the person's box). doubt(camera, frame) → (h,w) bool of what not to learn from, or None;
    relief(camera, frame) → (h,w) distances measured in that picture alone, or None."""

    RATE = {"home": 4.8e-4, "quats": 1e-3, "size": 5e-3, "opacity": 5e-2, "colour": 2.5e-3, "tint": 1.5e-3,
            "fade": 2e-2, "shift": 2e-4, "spin": 1e-3, "real_shift": 1e-3, "real_spin": 3e-3, "tone": 5e-4, "pose": 1e-4}
    WEIGHT = {"outline": 0.4, "looks": 0.2, "relief": 1.5, "strain": 0.2, "opacity": 0.003, "size": 0.003, "needle": 0.02,
              "tint": 0.02, "fade": 0.002, "slip": 2e-3, "bend": 3e-4}
    # a net of slips: its cells from top to bottom, the frames between its values, and how far one can go in all the steps
    ROWS, SLIP, REACH = 20, 8, 25

    def __init__(self, person, cameras, pictures, steps, doubt=None, relief=None, perceptual=None, limit=1_000_000,
                 filmed=0.5, seed=0, tick=lambda done, total: None):
        self.person, self.cameras, self.pictures, self.steps = person, cameras, pictures, steps
        self.doubt, self.relief, self.perceptual, self.limit, self.tick = doubt, relief, perceptual, limit, tick
        self.device, self.chance = person.device, random.Random(seed)
        self.plan = timetable(steps, cameras, person.motion.frames, seed, filmed)
        self.adam = Adam()
        n, d = len(cameras), self.device
        self.views = {"tone": [torch.eye(3, 4, device=d).requires_grad_(True) for _ in range(n)],
                      "pose": [torch.zeros(6, device=d, requires_grad=True) for _ in range(n)]}
        # how far each generated view puts its details from their place, in thousandths of its height: a net per view and time
        frames = person.motion.frames
        self.times = 1 if frames == 1 else (frames - 2) // self.SLIP + 2
        self.views["slip"] = [torch.zeros(2, self.ROWS + 1, max(2, round(self.ROWS * c.width / c.height)) + 1, device=d, requires_grad=True)
                              for c in cameras[1:] for _ in range(self.times)]
        visits = 1.4 * steps * min(2, self.times) / max(1, len(self.views["slip"]))              # 1.5 per step, in 94 % of them
        self.rate = dict(self.RATE, slip=min(max(self.REACH / visits, 0.01), 0.3))

    # -------------------------------------------------------------------------------------------------- one picture

    def look(self, i, frame, camera, placed, scale, back):
        """The error of one picture. placed: centres and turns of the splats."""
        person, cam, real = self.person, self.cameras[camera], camera == 0
        rgb, outline, box = self.pictures(camera, frame)
        top, left, h, w = window(box, cam.width, cam.height, scale, self.limit, self.chance)
        want, mask = (x[top:top + h, left:left + w].to(self.device, non_blocking=True).float() / 255 for x in (rgb, outline))
        if scale > 1:
            want = (want * mask[..., None])                             # colours count as much as they cover
            want, mask = F.avg_pool2d(torch.cat([want, mask[..., None]], 2).permute(2, 0, 1), scale).permute(1, 2, 0).split([3, 1], 2)
            mask = mask[..., 0]
        else:
            want = want * mask[..., None]
        K, w2c = cam.at(frame)
        K = torch.stack([(K[0] - K.new_tensor([0, 0, left])) / scale, (K[1] - K.new_tensor([0, 0, top])) / scale, K[2]])
        if not real:
            w2c = nudged(w2c, self.views["pose"][camera])
        means, quats = placed
        colours = torch.cat([person.colours(frame), person.filmed[:, None]], 1)
        out, cover, depth = render(means, quats, person.splats["size"].exp(), person.opacity(frame), colours, K, w2c, h // scale, w // scale)
        price = 0.0
        if not real and scale < 4:                                      # first the shape settles, from afar
            out, cover, depth, price = self.slipped(out, cover, depth, camera, frame, (top, left, h, w))
        out, filmed = out[..., :3], out[..., 3].detach()
        if not real:
            tone = self.views["tone"][camera]
            out = out @ tone[:, :3].T + cover[..., None] * tone[:, 3]
        a, b = out + (1 - cover[..., None]) * back, want + (1 - mask[..., None]) * back
        weight = torch.ones_like(cover)
        if not real:
            weight = 1 - 0.6 * filmed
            unsure = self.doubt(camera, frame) if self.doubt else None
            if unsure is not None and unsure.any():
                part = F.interpolate(unsure.float()[None, None], (cam.height, cam.width))[0, 0, top:top + h, left:left + w]
                weight = weight * (1 - F.max_pool2d(part[None, None], scale)[0, 0])
        loss = price + (weight * (0.8 * (a - b).abs().mean(2) + 0.2 * unlike(a, b) + self.WEIGHT["outline"] * (cover - mask).abs())).mean()
        if self.relief is not None:
            loss = loss + self.shape(depth, cover, mask, self.relief(camera, frame), (top, left, h, w), cam)
        if self.perceptual is not None and i >= 0.75 * self.steps and scale == 1:
            y, x = (self.chance.randrange(max(1, n - 448)) for n in a.shape[:2])
            a, b, sure = (v[y:y + 448, x:x + 448] for v in (a, b, weight[..., None]))
            # where the picture counts less, it is compared with something closer to what is drawn there
            loss = loss + self.WEIGHT["looks"] * self.perceptual(a, sure * b + (1 - sure) * a.detach())
        return loss

    def slipped(self, out, cover, depth, camera, frame, where):
        """What was drawn, bent as this view bends it. The network that drew the views puts their details some pixels off, each time
        elsewhere: without this the splats learn the blur of them all. → the three pictures, and the price of the slip: it stays
        smooth and small, so that the shape explains whatever it can."""
        (top, left, h, w), cam = where, self.cameras[camera]
        first = (camera - 1) * self.times
        k = min(frame // self.SLIP, max(0, self.times - 2))
        net, bend = self.views["slip"][first + k], 0.0
        if self.times > 1:
            u, other = frame / self.SLIP - k, self.views["slip"][first + k + 1]
            net, bend = net * (1 - u) + other * u, (net - other).square().mean()
        # by its length and not its square: small slips are noise, large ones are mistakes of the view
        far = (net.square().sum(0) + 0.04).sqrt().mean() - 0.2
        bend = bend + net.diff(dim=1).square().mean() + net.diff(dim=2).square().mean()
        rows, cols = cover.shape
        y, x = ((torch.arange(n, device=cover.device) + 0.5) / n for n in (rows, cols))
        at = torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)                                    # 0…1 in the piece
        size, piece = net.new_tensor([cam.width, cam.height]), net.new_tensor([w, h])
        whole = (net.new_tensor([left, top]) + at * piece) / size * 2 - 1
        # "border" also keeps the card away from cuDNN's own way of doing it
        off = F.grid_sample(net[None], whole[None], padding_mode="border", align_corners=True)[0].permute(1, 2, 0)
        off = off * cam.height / 1000 / piece
        drawn = torch.cat([out, cover[..., None], depth[..., None]], 2).permute(2, 0, 1)
        drawn = F.grid_sample(drawn[None], ((at + off) * 2 - 1)[None], padding_mode="border", align_corners=False)[0]
        return drawn[:-2].permute(1, 2, 0), drawn[-2], drawn[-1], self.WEIGHT["slip"] * far + self.WEIGHT["bend"] * bend

    def slips(self):
        """How far each generated view was found to put its details, in its own pixels: what 5 % of its net exceeds."""
        nets = [torch.stack(self.views["slip"][i:i + self.times]) for i in range(0, len(self.views["slip"]), self.times)]
        return [round(float(torch.quantile(v.detach().norm(dim=1), 0.95)) * c.height / 1000, 2) for v, c in zip(nets, self.cameras[1:])]

    def shape(self, depth, cover, mask, relief, where, cam):
        """What a camera sees must have the relief measured in its picture; how far it is as a whole may differ."""
        if relief is None:
            return 0.0
        top, left, h, w = where
        size = relief.new_tensor([cam.width, cam.height])
        x = left + (torch.arange(cover.shape[1], device=cover.device) + 0.5) * w / cover.shape[1]
        y = top + (torch.arange(cover.shape[0], device=cover.device) + 0.5) * h / cover.shape[0]
        at = torch.stack(torch.meshgrid(x, y, indexing="xy"), -1).reshape(-1, 2) / size * 2 - 1
        measured = hull.sample(relief, at).view_as(cover)
        ok = (cover > 0.9) & (mask > 0.9) & torch.isfinite(measured) & (measured > 0)
        if ok.sum() < 100:
            return 0.0
        far = depth[ok] / cover[ok]
        off = torch.log(far) - torch.log(measured[ok])
        return self.WEIGHT["relief"] * (off - off.detach().median()).abs().clamp(max=0.03).mean()

    # ----------------------------------------------------------------------------------------------------- all of them

    def run(self):
        person, steps, start = self.person, self.steps, time.time()
        self.who_is_filmed()
        for i, (frame, looks) in enumerate(self.plan):
            t = i / steps
            scale = 4 if t < 0.06 else 2 if t < 0.2 else 1
            back = torch.rand(3, device=self.device)
            loss = 0.0
            for real in sorted({c == 0 for c in looks}):                # generated views first, as in the timetable
                means, quats, extra = person.place(frame, real)
                for c in looks:
                    if (c == 0) == real:
                        loss = loss + self.look(i, frame, c, (means, quats), scale, back)
                loss = loss + self.WEIGHT["strain"] * person.motion.strain(frame, extra)
            loss = loss + self.manners(frame)
            loss.backward()
            self.update(t)
            if i % 100 == 99:
                if 0.02 < t < 0.85:
                    self.reborn()
                if i % 500 == 499:
                    self.who_is_filmed()
            self.tick(i + 1, steps)
        return time.time() - start

    def manners(self, frame):
        """What keeps the splats in order when the pictures do not say."""
        s, person, w = self.person.splats, self.person, self.WEIGHT
        two = s["size"].topk(2, dim=1).values
        loss = (w["opacity"] * s["opacity"].sigmoid().mean() + w["size"] * s["size"].exp().mean()
                + w["needle"] * F.relu(two[:, 0] - two[:, 1] - math.log(6)).mean())
        if person.motion.frames > 1:
            for name, step in (("tint", person.TINT), ("fade", person.FADE)):
                a, b, _ = person.around(name, frame, step)
                loss = loss + w[name] * ((a - b).abs().mean() + a.abs().mean())
        return loss

    def update(self, t):
        fade = {"home": 0.01, "shift": 0.05, "spin": 0.05, "real_shift": 0.05, "real_spin": 0.05, "tone": 0.1, "pose": 0.05, "slip": 0.1}
        everything = [(k, k.rstrip("0123456789"), v) for k, v in self.person.splats.items()]
        for group in (self.person.motion.learned, self.views):
            everything += [(f"{k}{i}", k, v) for k, values in group.items() for i, v in enumerate(values)]
        for name, kind, value in everything:
            if value.grad is not None:
                self.adam.step(name, value, self.rate[kind] * fade.get(kind, 0.3 if t > 0.85 else 1.0) ** (t if kind in fade else 1))
        with torch.no_grad():                                           # the faintest wander about to find work
            s, lr = self.person.splats, self.RATE["home"] * 0.01 ** t
            if t < 0.85:
                idle = torch.sigmoid(100 * ((1 - s["opacity"].sigmoid()) - 0.995))
                some = (idle > 1e-3).nonzero()[:, 0]
                if len(some):
                    R, size = rotation(s["quats"][some]), s["size"][some].exp()
                    step = (R.mT @ torch.randn(len(some), 3, 1, device=self.device))[..., 0] * size ** 2
                    s["home"][some] += (R @ step[..., None])[..., 0] * idle[some, None] * lr * 5e5

    @torch.no_grad()
    def reborn(self):
        """Splats that have faded start again as copies of one that works, which shares its weight with them."""
        person, s = self.person, self.person.splats
        o = s["opacity"].sigmoid()
        dead = (o < DEAD).nonzero()[:, 0]
        if not len(dead) or len(dead) > 0.9 * len(o):
            return
        chance = o * (1 + 2 * person.filmed)
        chance[dead] = 0
        parents = torch.multinomial(chance, len(dead), replacement=True)
        times = torch.bincount(parents, minlength=len(o)) + 1
        who = (times > 1).nonzero()[:, 0]
        opacity, shrink = shared(o[who], times[who])
        s["opacity"][who] = torch.log(opacity / (1 - opacity))
        s["size"][who] += torch.log(shrink)[:, None]
        for name, v in s.items():
            v[dead] = v[parents]
            self.adam.forget(name, dead)
            self.adam.forget(name, who)
        person.nodes[dead], person.weights[dead], person.filmed[dead] = person.nodes[parents], person.weights[parents], person.filmed[parents]

    @torch.no_grad()
    def seen(self, frame, camera):
        """Which splats a camera sees at a frame (N,) bool: nothing opaque is in front of them."""
        person, cam = self.person, self.cameras[camera]
        means, quats, _ = person.place(frame, camera == 0)
        k = min(1.0, 640 / cam.height)
        h, w = round(cam.height * k), round(cam.width * k)
        K, w2c = cam.at(frame)
        _, cover, depth = render(means, quats, person.splats["size"].exp(), person.opacity(frame), person.nodes[:, :1].float() * 0,
                                 torch.diag(K.new_tensor([w / cam.width, h / cam.height, 1])) @ K, w2c, h, w)
        where, z = hull.look(means, cam.shot(frame))
        front = hull.sample(depth / cover.clamp(min=1e-3), where)
        return (where.abs() < 1).all(1) & (hull.sample(cover, where) > 0.5) & (z < front + 0.015)

    @torch.no_grad()
    def who_is_filmed(self):
        frames = sorted(self.cameras[0].frames)
        some = frames[::max(1, len(frames) // 5)][:6]
        self.person.filmed = sum(self.seen(f, 0).float() for f in some) / len(some)


def shared(opacity, times):
    """The opacity and the change of size with which ``times`` copies of a splat look like the one there was."""
    o, n = opacity.double().clamp(max=1 - 1e-6), times.double()
    new = 1 - (1 - o) ** (1 / n)
    total, binomial = torch.zeros_like(o), n.clone()
    for j in range(int(times.max())):
        now = j < n
        total = total + torch.where(now, (-1) ** j * binomial * new ** (j + 1) / math.sqrt(j + 1), 0.0)
        binomial = binomial * (n - j - 1) / (j + 2)
    return new.clamp(1e-6, 1 - 1e-6).float(), (o / total.clamp(min=1e-9)).clamp(0.2, 1.0).float()


# ------------------------------------------------------------------------------------------------- once it is learned

def crowd(x, cell):
    """How many of the points (N,3) are in the cube of ``cell`` metres of each one and in the 26 around it (N,)."""
    at = torch.floor((x - x.amin(0)) / cell).long() + 1
    side = at.amax(0) + 2
    key = lambda c: (c[:, 0] * side[1] + c[:, 1]) * side[2] + c[:, 2]                                 # noqa: E731
    cubes, count = key(at).unique(return_counts=True)
    total = torch.zeros(len(x), device=x.device, dtype=torch.long)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                k = key(at + at.new_tensor([dx, dy, dz]))
                i = torch.searchsorted(cubes, k).clamp(max=len(cubes) - 1)
                total += torch.where(cubes[i] == k, count[i], 0)
    return total


@torch.no_grad()
def tidy(person, cameras, pictures, frames):
    """Takes away what only shows as dirt from new places: splats that do nothing, needles, specks on their own and what
    sticks out of the outlines. → how many of each. These checks and most of their limits are those of clean.py in
    ComfyUI-SplatKit (MIT License, Copyright (c) 2026 mickmumpitz)."""
    o = torch.stack([person.opacity(f) for f in frames]).amax(0)
    size = person.splats["size"].exp().sort(1).values
    faint = o < 0.02
    needle = (size[:, 2] > 8 * size[:, 1]) & (size[:, 2] > 0.03)
    x = person.place(person.motion.rest, False)[0]
    solid = (o > 0.1) & ~needle
    lone = torch.zeros_like(faint)
    if solid.any():
        lone[solid] = crowd(x[solid], 0.03) < 4
    shown, inside = torch.zeros_like(o), torch.zeros_like(o)
    for f in frames:
        for c, cam in enumerate(cameras):
            if f not in cam.frames:
                continue
            where, z = hull.look(person.place(f, c == 0)[0], cam.shot(f))
            there = (z > 0.05) & (where.abs() < 1).all(1)
            mask = (pictures(c, f)[1].to(o.device) > 60).float()[None, None]
            grow = max(1, round(cam.height / 160))
            mask = F.max_pool2d(F.max_pool2d(mask, grow)[None, 0], 3, 1, 1)[0, 0]
            shown += there
            inside += there & (hull.sample_nearest(mask, where) > 0.5)
    out = (shown >= 4) & (inside < 0.5 * shown)
    person.keep((~(faint | needle | lone | out)).nonzero()[:, 0])
    return {"faint": int(faint.sum()), "needles": int(needle.sum()), "specks": int(lone.sum()), "outside": int(out.sum())}


@torch.no_grad()
def close_gaps(person, block, skin, shots, frame):
    """What no camera saw (the back, when the cameras only went half way round; the soles) is closed with the surface of
    the solid and the nearest colours, so that nobody looks into a hollow body. → how many splats were added."""
    x, n = hull.surface(block)
    colours, seen = hull.paint(x, n, shots, block["voxel"])
    now = person.place(frame, False)[0][person.opacity(frame) > 0.3]
    gap = (seen <= 0) & (nearest_distance(x, now) > 3 * block["voxel"])
    # single cubes are noise of the outlines
    if gap.sum() < 20:
        return 0
    gap[gap.clone()] = crowd(x[gap], 2 * block["voxel"]) > 8
    if not gap.any():
        return 0
    m, v = int(gap.sum()), block["voxel"]
    nodes, weights, home, _ = person.motion.bind(x[gap] - 0.5 * v * n[gap], skin, frame)
    new = Person({"home": home, "colours": colours[gap], "size": x.new_tensor([0.8 * v, 0.8 * v, 0.3 * v]).expand(m, 3),
                  "quats": facing(n[gap]), "opacity": torch.full((m,), 0.95, device=x.device), "nodes": nodes,
                  "weights": weights}, person.motion)
    person.splats = {k: torch.cat([a.detach(), new.splats[k].detach()]) for k, a in person.splats.items()}
    person.nodes, person.weights = torch.cat([person.nodes, nodes]), torch.cat([person.weights, weights])
    person.filmed = torch.cat([person.filmed, torch.full((m,), -1.0, device=x.device)])            # -1: nobody saw it
    return m


@torch.no_grad()
def in_order(person):
    """Neighbours one after another (Morton order of the rest frame): clips compress better."""
    x = person.splats["home"]
    q = ((x - x.amin(0)) / (x.amax(0) - x.amin(0)).max().clamp(min=1e-6) * 1023).long()
    code = torch.zeros(len(x), dtype=torch.long, device=x.device)
    for bit in range(10):
        for axis in range(3):
            code |= ((q[:, axis] >> bit) & 1) << (3 * bit + axis)
    person.keep(code.argsort())


@torch.no_grad()
def before_camera(person, frame, w2c):
    """The splats of a frame as the filming camera has them: at the origin, looking along +z."""
    means, quats, _ = person.place(frame, True)
    R = w2c[:3, :3]
    turn = quats.new_tensor(quaternion(R[None].double().cpu().numpy()))
    return {"means": means @ R.T + w2c[:3, 3], "scales": person.splats["size"].exp(), "quats": after(turn.expand(len(quats), 4), quats),
            "colors": person.colours(frame).clamp(max=1), "opacity": person.opacity(frame)}
