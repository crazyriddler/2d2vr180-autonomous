"""Geometry of the front engine (2D2VR 3.0): from depth maps to surfaces that hold up when the head moves.

Everything works on log depth (H,W) with NaN where unknown, on the GPU, and is shared by photos and videos:
  Anchor          the implicit network draws fine relief and sharp edges, but its overall shape drifts from what was
                  measured (MoGe-3, Sapiens2 on people). The difference is spread over each surface - never across a
                  depth edge - and added back: the measured shape with the network's detail.
  sharpen_edges   no depth in between the two sides of an edge: those are the splats that float between a person and
                  the background and leave trails in VR.
  hidden_band     the strip of background a person hides and the head can uncover: the surface seen next to the edge,
                  carried on behind it. As wide as the parallax of a head movement asks, no more.
  Stabiliser      depth of a video that does not breathe: each frame follows the previous one along the motion of the
                  picture where both agree, and drifts back slowly to what is measured.
torch only (OpenCV for the optical flow), in the runtime 'photo-cu128'.
"""

import math

import torch
import torch.nn.functional as F

NAN = float("nan")


# ------------------------------------------------------------------------------------------------------ helpers

def dilate(mask, r):
    """A bool map grown by r pixels (square)."""
    if r <= 0:
        return mask
    return F.max_pool2d(mask[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0


def median(x):
    """The median of many values (torch.quantile stops at 16 million)."""
    x = x.reshape(-1).float()
    if len(x) > 8_000_000:
        x = x[:: len(x) // 8_000_000 + 1]
    return x.median()


def quantile(x, q):
    x = x.reshape(-1).float()
    if len(x) > 8_000_000:
        x = x[:: len(x) // 8_000_000 + 1]
    return torch.quantile(x, q)


def steps(logd, rel):
    """Pixels with a depth step larger than ``rel`` (log units) to a direct neighbour. Unknown pixels have none."""
    ok = torch.isfinite(logd)
    v = torch.nan_to_num(logd)
    out = torch.zeros_like(ok)
    dx = ((v[:, 1:] - v[:, :-1]).abs() > rel) & ok[:, 1:] & ok[:, :-1]
    dy = ((v[1:] - v[:-1]).abs() > rel) & ok[1:] & ok[:-1]
    out[:, 1:] |= dx
    out[:, :-1] |= dx
    out[1:] |= dy
    out[:-1] |= dy
    return out


def resize_log(logd, size):
    """A log depth map at another size; unknown pixels do not leak in and edges are not blended."""
    if tuple(logd.shape) == tuple(size):
        return logd
    ok = torch.isfinite(logd)
    v = torch.nan_to_num(logd)[None, None]
    num = F.interpolate(v * ok[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
    den = F.interpolate(ok[None, None].float(), size=size, mode="bilinear", align_corners=False)[0, 0]
    near = F.interpolate(logd[None, None], size=size, mode="nearest-exact")[0, 0]
    edge = F.interpolate(dilate(steps(logd, 0.03), 1)[None, None].float(), size=size, mode="nearest-exact")[0, 0] > 0
    out = torch.where(den > 0.999, num / den.clamp(min=1e-6), near)
    return torch.where(edge, near, out)


def sample(fmap, yx):
    """Bilinear values of a (C,H,W) map at points (N,2) given as y, x in [-1, 1] -> (N,C)."""
    return F.grid_sample(fmap[None], yx.flip(-1)[None, None], mode="bilinear", padding_mode="border",
                         align_corners=False)[0, :, 0].T


# --------------------------------------------------------------------------------------- the measured shape, kept

class _Grid:
    """Values at (row, column, log depth) averaged into a coarse 3D grid: neighbours count only when they are at a
    similar depth, so nothing is averaged across a depth edge (a bilateral grid)."""

    def __init__(self, y, x, z, value, weight, cell, depth_cell, shape):
        self.cell, self.depth_cell = float(cell), float(depth_cell)
        self.lo = float(z.min()) if len(z) else 0.0
        hi = float(z.max()) if len(z) else 1.0
        nz = min(int((hi - self.lo) / depth_cell) + 1, 256)
        self.n = (nz + 4, int(shape[0] / cell) + 5, int(shape[1] / cell) + 5)
        iz, iy, ix = (t.round().long() for t in self._coords(y, x, z))
        idx = (iz.clamp(0, self.n[0] - 1) * self.n[1] + iy) * self.n[2] + ix
        acc = torch.zeros(2, self.n[0] * self.n[1] * self.n[2], device=value.device)
        acc[0].index_add_(0, idx, value * weight)
        acc[1].index_add_(0, idx, weight)
        g = acc.reshape(2, 1, *self.n)
        k = value.new_tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16
        for shape_k, pad in (((1, 1, 5, 1, 1), (2, 0, 0)), ((1, 1, 1, 5, 1), (0, 2, 0)), ((1, 1, 1, 1, 5), (0, 0, 2))):
            g = F.conv3d(g, k.view(shape_k), padding=pad)
        self.g = g[:, 0][None]                       # (1, 2, nz, ny, nx)

    def _coords(self, y, x, z):
        return (z - self.lo) / self.depth_cell + 2, y / self.cell + 2, x / self.cell + 2

    def at(self, y, x, z, chunk=4_000_000):
        """-> (sum of weighted values, sum of weights) around each point."""
        out = []
        for s in range(0, len(y), chunk):
            c = self._coords(y[s:s + chunk], x[s:s + chunk], z[s:s + chunk])
            p = torch.stack([2 * c[i] / (self.n[i] - 1) - 1 for i in (2, 1, 0)], -1)
            out.append(F.grid_sample(self.g, p[None, None, None], mode="bilinear", padding_mode="border",
                                     align_corners=True)[0, :, 0, 0])
        out = torch.cat(out, 1)
        return out[0], out[1]


class Anchor:
    """Brings a detailed depth to a measured one. ``fine`` and ``ref``: log depth maps of the same picture on the same
    (H,W) grid. ``people`` (H,W in [0,1]): where the measurement is trusted down to small shapes (a nose, a fold).

    Calling it with points (y, x in pixels of that grid; the fine log depth there) returns their corrected log depth,
    at any resolution. The correction is the smooth part of ref - fine on each surface."""

    def __init__(self, fine, ref, people=None, cell=16.0, depth_cell=0.06, people_cell=4.0, clip=0.35, support=0.02):
        h, w = self.shape = tuple(fine.shape)
        dev = fine.device
        ok = torch.isfinite(fine) & torch.isfinite(ref)
        self.used = int(ok.sum()) >= 100
        self.shift, self.levels = 0.0, []
        self.report = {"used": self.used}
        if not self.used:
            return
        diff = torch.nan_to_num(ref - fine)
        self.shift = float(median(diff[ok]))
        diff = diff - self.shift
        self.report.update(scale=round(math.exp(self.shift), 4), disagreement=round(float(median(diff[ok].abs())), 4))
        ok &= (diff.abs() < clip) & ~dilate(steps(fine, 0.04) | steps(ref, 0.04), 2)
        if int(ok.sum()) < 100:
            return
        # each level corrects what the previous ones left: the coarse one everywhere, then finer and finer
        todo = [(cell * 5, depth_cell * 3, None), (cell, depth_cell, None)]
        if people is not None and float(people.max()) > 0:
            todo += [(c, depth_cell, people) for c in (people_cell * 2, people_cell, people_cell)]
        for c, dc, where in todo:
            use = ok if where is None else ok & (where > 0)
            if int(use.sum()) < 100:
                continue
            y, x = use.nonzero().float().unbind(1)
            z = fine[use]
            weight = torch.ones(len(z), device=dev) if where is None else where[use]
            rest = diff[use] - self._smooth(y, x, z)
            self.levels.append((_Grid(y, x, z, rest, weight, c, dc, (h, w)), support * c * c, where))

    def _smooth(self, y, x, z):
        v = torch.zeros_like(z)
        for grid, eps, where in self.levels:
            num, den = grid.at(y, x, z)
            d = num / (den + eps)                     # nothing where the level knows nothing
            if where is not None:
                h, w = where.shape
                d = d * sample(where[None], torch.stack([(y + 0.5) / h * 2 - 1, (x + 0.5) / w * 2 - 1], -1))[:, 0]
            v = v + d
        return v

    def __call__(self, y, x, z):
        return z + self.shift + self._smooth(y, x, z) if self.used else z

    def map(self, fine):
        """The whole corrected map, for a fine map at any resolution."""
        h, w = fine.shape
        if not self.used:
            return fine
        gh, gw = self.shape
        ys = (torch.arange(h, device=fine.device) + 0.5) * gh / h - 0.5
        xs = (torch.arange(w, device=fine.device) + 0.5) * gw / w - 0.5
        ok = torch.isfinite(fine).reshape(-1)
        y, x = ys[:, None].expand(h, w).reshape(-1), xs[None].expand(h, w).reshape(-1)
        out = torch.full((h * w,), NAN, device=fine.device)
        out[ok] = self(y[ok], x[ok], fine.reshape(-1)[ok])
        return out.reshape(h, w)


# ------------------------------------------------------------------------------------------------------ the far

def backdrop_depth(logd, limit=5.5):
    """Where the sky goes: somewhat behind everything measured, at least 20 m away."""
    ok = torch.isfinite(logd)
    if not bool(ok.any()):
        raise ValueError("no measured depth in the picture")
    return min(max(float(quantile(logd[ok], 0.995)) + 0.7, math.log(20.0)), limit)


def fill_far(logd, fine, sky=None, big=0.01):
    """Depth for the places without a measurement. Large ones (``big`` of the picture) are the sky, or what is seen
    through a window: they go to the backdrop. In small ones the detailed network decides.
    -> (log depth without holes, where it is backdrop)."""
    ok = torch.isfinite(logd)
    if bool(ok.all()):
        return logd, torch.zeros_like(ok)
    sky = backdrop_depth(logd) if sky is None else sky
    import cv2

    n, label, stats, _ = cv2.connectedComponentsWithStats((~ok).byte().cpu().numpy(), connectivity=8)
    large = stats[:, cv2.CC_STAT_AREA] >= big * ok.numel()
    large[0] = False                                                          # 0 is what was measured
    f = torch.nan_to_num(fine, nan=sky)
    back = torch.from_numpy(large[label]).to(ok.device) | (~ok & (f > sky - 0.45))
    return torch.where(ok, logd, torch.where(back, torch.full_like(f, sky), f)), back


# ---------------------------------------------------------------------------------------------------------- edges

def _grow(value, known, n, need=None):
    """(C,H,W) values known on ``known`` (H,W bool) carried outwards, n pixels at most."""
    v, m = (value * known)[None], known[None, None].float()
    for _ in range(int(n)):
        if need is not None and bool(((m[0, 0] > 0) | ~need).all()):
            break
        num, den = F.avg_pool2d(v, 3, 1, 1), F.avg_pool2d(m, 3, 1, 1)
        new = ((m == 0) & (den > 0)).float()
        v, m = v + new * (num / den.clamp(min=1e-9)), m + new
    return v[0], m[0, 0] > 0


def sharpen_edges(logd, image, rel=0.04, radius=3):
    """Depth near depth edges sent to one of its two sides, chosen by the pixel's colour (and by its own depth when
    the colours are alike). logd (H,W) without unknowns, image (3,H,W). -> (log depth, share of pixels changed)."""
    band = dilate(steps(logd, rel), radius)
    if not bool(band.any()):
        return logd, 0.0
    r = 2 * radius + 1
    L = logd[None, None]
    near, far = -F.max_pool2d(-L, 2 * r + 1, 1, r)[0, 0], F.max_pool2d(L, 2 * r + 1, 1, r)[0, 0]
    mid, sides = 0.5 * (near + far), ~band & (far - near > rel)
    fg, bg = sides & (logd < mid), sides & (logd >= mid)
    v = torch.cat([logd[None], image])
    reach = 6 * radius + 8
    vf, mf = _grow(v, fg, reach, band)
    vb, mb = _grow(v, bg, reach, band)
    df, db = (image - vf[1:]).norm(dim=0), (image - vb[1:]).norm(dim=0)
    colour = (df - db) / (df + db + 1e-3)                                   # < 0: the near side's colour
    own = (logd - 0.5 * (vf[0] + vb[0])) / (vb[0] - vf[0]).abs().clamp(min=1e-6)
    real = band & mf & mb & (vb[0] - vf[0] > rel)
    side = torch.where(0.7 * colour + 0.6 * own.clamp(-1, 1) < 0, vf[0], vb[0])
    # a pixel already on one of the sides keeps its own value there: slopes next to an edge stay slopes
    keep = (logd - side).abs() < 0.5 * rel
    out = torch.where(real & ~keep, side, logd)
    return out, float((real & ~keep).float().mean())


# ------------------------------------------------------------------------------------------- behind the silhouettes

def _neighbours(x):
    """(C,H,W) -> (C,9,H,W): each pixel's 3 x 3 surroundings (repeated at the border)."""
    c, h, w = x.shape
    return F.unfold(F.pad(x[None], (1, 1, 1, 1), mode="replicate"), 3).reshape(c, 9, h, w)


def hidden_band(logd, image, f_px, move=0.2, rel=0.06, max_px=96, rim=2, fade=0.35):
    """What the near side of each depth edge hides and a head movement of ``move`` metres uncovers.

    The far surface next to the edge is carried on behind the near one, pixel by pixel, for as long as the parallax
    asks (f_px * move * (1 / near - 1 / far) pixels). Its colour comes from ``rim`` pixels away from the edge, where
    the picture is not mixed with the near side. logd (H,W) without unknowns; image (3,H,W).
    -> (log depth (H,W, NaN = nothing hidden), colour (3,H,W), strength (H,W) in [0,1], fading at the far end)."""
    h, w = logd.shape
    none = torch.full_like(logd, NAN)
    if not bool(steps(logd, rel).any()):
        return none, image, torch.zeros_like(logd)
    # colours next to an edge are mixed with the near side: taken from a little farther on the same surface
    rgb = image
    if rim > 0:
        nearest = -F.max_pool2d(-logd[None, None], 2 * rim + 1, 1, rim)[0, 0]
        mixed = logd > nearest + rel
        v = torch.cat([logd[None], image])
        for _ in range(rim + 1):
            nb, free = _neighbours(v), _neighbours((~mixed)[None].float())[0] > 0
            same = free & ((nb[0] - logd).abs() < rel)
            n = same.sum(0)
            fix = mixed & (n > 0)
            mean = (nb[1:] * same).sum(1) / n.clamp(min=1)
            v = torch.cat([logd[None], torch.where(fix, mean, v[1:])])
            mixed = mixed & ~fix
        rgb = v[1:]
    src = torch.cat([logd[None], rgb])                         # what each pixel hands on: its own surface at first
    got = torch.zeros_like(logd, dtype=torch.bool)
    order = torch.zeros_like(logd)
    need = torch.zeros_like(logd)
    inv = torch.exp(-logd)
    for i in range(1, int(max_px) + 1):
        nb = _neighbours(src)
        far = nb[0].amax(0)
        reach = f_px * move * (inv - torch.exp(-far))
        new = ~got & (far > logd + rel) & (reach >= i)
        if not bool(new.any()):
            break
        w_ = (nb[0] > far - rel).float()
        mean = (nb * w_).sum(1) / w_.sum(0)
        src = torch.where(new, mean, src)
        order = torch.where(new, torch.full_like(order, float(i)), order)
        need = torch.where(new, reach.clamp(max=max_px), need)
        got |= new
    if not bool(got.any()):
        return none, image, torch.zeros_like(logd)
    for _ in range(4):                                         # the streaks of the growth, smoothed on each surface
        nb = _neighbours(src)
        w_ = ((nb[0] - src[0]).abs() < rel).float()
        src = torch.where(got, (nb * w_).sum(1) / w_.sum(0).clamp(min=1), src)
    strength = ((need - order + 1) / (fade * need).clamp(min=1.0)).clamp(0, 1) * got
    return torch.where(got, src[0], none), src[1:].clamp(0, 1), strength


def patches(logd, colour, strength, fx, fy, step, opacity=0.97, everywhere=False):
    """Splats of a hidden band: small discs facing the camera, one every ``step`` pixels of the map (principal point at
    its centre). ``everywhere``: one per grid point even where nothing is hidden (opacity 0), as videos need.
    -> dict of means, scales, quats (w,x,y,z), colors, opacity."""
    h, w = logd.shape
    ys = torch.arange(step // 2, h, step, device=logd.device)
    xs = torch.arange(step // 2, w, step, device=logd.device)
    y, x = ys[:, None].expand(len(ys), len(xs)).reshape(-1), xs[None].expand(len(ys), len(xs)).reshape(-1)
    ld, a = logd[y, x], strength[y, x]
    on = torch.isfinite(ld) & (a > 0)
    if not everywhere:
        y, x, ld, a, on = y[on], x[on], ld[on], a[on], on[on]
    z = torch.exp(torch.where(on, ld, torch.zeros_like(ld)))
    m = torch.stack([(x + 0.5 - w / 2) / fx * z, (y + 0.5 - h / 2) / fy * z, z], -1)
    s = z[:, None] * step * torch.stack([torch.full_like(z, 0.62 / fx), torch.full_like(z, 0.62 / fy),
                                         torch.full_like(z, 0.15 / max(fx, fy))], -1)
    q = torch.zeros(len(z), 4, device=logd.device)
    q[:, 0] = 1
    return {"means": m, "scales": s, "quats": q, "colors": colour[:, y, x].T,
            "opacity": torch.where(on, opacity * a, torch.zeros_like(a))}


def solid_in_front(opacity, behind):
    """Splats with a hidden band right behind them made more opaque, so the background does not shine through.
    ``behind``: the band's strength at each splat."""
    return torch.where(behind > 0, 1 - (1 - opacity) ** 2, opacity)


# ------------------------------------------------------------------------------------------------------ in a video

def optical_flow(a, b, side=512):
    """Dense motion between two uint8 pictures (H,W,3): where each pixel of ``a`` is in ``b``, in pixels (H,W,2)."""
    import cv2
    import numpy as np

    h, w = a.shape[:2]
    s = min(1.0, side / max(h, w))
    size = (max(32, round(w * s)), max(32, round(h * s)))
    ga, gb = (cv2.cvtColor(cv2.resize(im, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for im in (a, b))
    f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(ga, gb, None)
    f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
    return f * np.array([w / size[0], h / size[1]], np.float32)


class Stabiliser:
    """Depth maps of consecutive frames made consistent. Call it once per frame, in order, with the frame's log depth
    (H,W, NaN = unknown) and its picture (H,W,3 uint8): returns the depth to use and what was done."""

    def __init__(self, leak=0.03, hold=0.8, limit=0.22, flow=optical_flow):
        self.leak, self.hold, self.limit, self.flow = leak, hold, limit, flow
        self.prev = None

    def reset(self):
        self.prev = None

    def _follow(self, logd, img):
        """The previous frame's depth and picture seen from this frame, and where that can be trusted."""
        dev = logd.device
        h, w = logd.shape
        plog, pimg = self.prev
        back = torch.from_numpy(self.flow(img, pimg)).to(dev)              # this frame -> the previous one
        forth = torch.from_numpy(self.flow(pimg, img)).to(dev)
        ys, xs = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32),
                                torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
        px, py = xs + back[..., 0], ys + back[..., 1]
        g = torch.stack([(px + 0.5) / w * 2 - 1, (py + 0.5) / h * 2 - 1], -1)[None]
        inside = (px >= 0) & (py >= 0) & (px <= w - 1) & (py <= h - 1)
        pt = torch.from_numpy(pimg.copy()).to(dev).permute(2, 0, 1)[None].float()
        ct = torch.from_numpy(img.copy()).to(dev).permute(2, 0, 1).float()
        known = torch.isfinite(plog) & ~dilate(steps(plog, 0.03), 1)
        src = torch.cat([torch.nan_to_num(plog)[None, None], known[None, None].float(), pt,
                         forth.permute(2, 0, 1)[None]], 1)
        s = F.grid_sample(src, g, mode="bilinear", padding_mode="border", align_corners=False)[0]
        move = back.norm(dim=-1)
        loop = torch.hypot(back[..., 0] + s[5], back[..., 1] + s[6])       # there and back again
        change = (s[2:5] - ct).abs().amax(0)
        ok = inside & (s[1] > 0.999) & torch.isfinite(logd) & (loop < 1.0 + 0.05 * move) & (change < 24)
        return s[0], ok, move, change

    def __call__(self, logd, img):
        info = {"scale": 1.0, "followed": 0.0}
        if self.prev is not None and self.prev[0].shape == logd.shape:
            was, ok, move, change = self._follow(logd, img)
            share = float(ok.float().mean())
            info["followed"] = round(share, 3)
            if share > 0.05:
                diff = torch.where(ok, was - torch.nan_to_num(logd), torch.zeros_like(logd))
                m = float(median(diff[ok]))
                if abs(m) < 0.35:
                    m = max(-self.limit, min(self.limit, m * (1 - self.leak)))
                    out = logd + m
                    # regions that swell and shrink on their own (still parts count most), on each surface
                    e = diff - m
                    use = ok & (e.abs() < 0.15)
                    if int(use.sum()) > 500:
                        y, x = use.nonzero().float().unbind(1)
                        wgt = 1.0 / (1.0 + move[use] + change[use] / 8)
                        cell = max(logd.shape) / 20
                        grid = _Grid(y, x, logd[use], e[use], wgt, cell, 0.12, logd.shape)
                        fin = torch.isfinite(logd)
                        yy, xx = fin.nonzero().float().unbind(1)
                        num, den = grid.at(yy, xx, logd[fin])
                        local = torch.zeros_like(logd)
                        local[fin] = num / (den + 0.02 * cell * cell)
                        out = out + (1 - self.leak) * local
                    # and pixel by pixel, unless the depth really changed
                    e = was - out
                    a = torch.where(ok, self.hold * torch.exp(-(e / 0.025) ** 2), torch.zeros_like(e))
                    logd = torch.where(torch.isfinite(logd), out + a * torch.nan_to_num(e), logd)
                    info["scale"] = round(math.exp(m), 4)
        self.prev = (logd, img)
        return logd, info


class Hold:
    """Numbers attached to fixed points of the picture (colours, the network's splat numbers, depth) that follow the
    video at once where it changes and settle where it does not: still parts neither flicker nor take up space."""

    def __init__(self, slow=0.2):
        self.slow, self.prev = slow, {}

    def reset(self):
        self.prev = {}

    def pace(self, rgb, still=2.0, moving=10.0):
        """How much of the new values each point takes, from how much its colour (N,3 in [0,1]) changed."""
        p = self.prev.get("rgb")
        if p is None or p.shape != rgb.shape:
            return torch.ones(len(rgb), 1, device=rgb.device)
        d = (rgb - p).abs().amax(-1, keepdim=True) * 255
        return (self.slow + (1 - self.slow) * (d - still) / (moving - still)).clamp(self.slow, 1.0)

    def __call__(self, name, value, pace):
        p = self.prev.get(name)
        if p is not None and p.shape == value.shape:
            value = p + pace.view(-1, *[1] * (value.dim() - 1)) * (value - p)
        self.prev[name] = value
        return value
