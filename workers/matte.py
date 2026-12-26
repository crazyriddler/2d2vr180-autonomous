"""Cutting the subject out of a picture: how much of every pixel is the subject, and the subject's own colour there.

The outline comes from BiRefNet (ZhengPeng7/BiRefNet, MIT), run through the copy of its network that TripoSplat ships
(triposplat_model.py). It looks at 1024x1024 pixels, so a photo gets two looks: the whole picture to find the subject,
then the subject alone, filling those pixels.
"""

import numpy as np

SIDE = 1024
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def box_blur(x, size):
    """Mean of x (B,C,H,W) over a size x size window; at the borders, over the part of it inside the picture."""
    import torch
    import torch.nn.functional as F

    for dim in (2, 3):
        n = x.shape[dim]
        at = torch.arange(n, device=x.device) - size // 2
        lo, hi = at.clamp(min=0), (at + size).clamp(max=n)
        total = F.pad(x.cumsum(dim), (0, 0, 1, 0) if dim == 2 else (1, 0))
        count = (hi - lo).to(x.dtype).view((-1, 1) if dim == 2 else (-1,))
        x = (total.index_select(dim, hi) - total.index_select(dim, lo)) / count
    return x


def own_colours(rgb, alpha):
    """The subject's colour where the outline is soft (hair, blur): those pixels also carry the background, which would
    glow around the subject elsewhere. After Forte, "Approximate Fast Foreground Colour Estimation" (ICIP 2021): the
    colours of both sides near each pixel explain its mix; here the purest pixels of each side count most (closer in
    every case tried). rgb (B,3,H,W) and alpha (B,1,H,W) in 0..1."""
    front, back = rgb, rgb
    unit = max(rgb.shape[-2:]) / 1280       # the width of a soft edge grows with the picture
    for size in (30, 6):
        size = max(3, round(size * unit))
        pure, other = alpha ** 4, (1 - alpha) ** 4
        near = box_blur(front * pure, size) / (box_blur(pure, size) + 1e-6)
        far = box_blur(back * other, size) / (box_blur(other, size) + 1e-6)
        front = (near + alpha * (rgb - alpha * near - (1 - alpha) * far)).clamp(0, 1)
        back = far
    return front


def bounds(mask, margin=0.0):
    """(top, bottom, left, right) of the pixels set in a (H,W) mask, with a margin (part of its size); None if empty."""
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(rows):
        return None
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    my, mx = margin * (y1 - y0), margin * (x1 - x0)
    return (max(0, int(y0 - my)), min(mask.shape[0], int(np.ceil(y1 + my))),
            max(0, int(x0 - mx)), min(mask.shape[1], int(np.ceil(x1 + mx))))


def overlap(a, b):
    """Intersection over union of two masks (numpy or torch)."""
    return float((a & b).sum()) / max(1.0, float((a | b).sum()))


class Matte:
    """Outlines of the subject. Pictures go in and come out as (B,3,H,W) and (B,1,H,W), 0..1, on the device."""

    def __init__(self, path, device, batch=2, log=print):
        import torch
        from triposplat_model import BiRefNet

        # half precision on the card: torchvision's deformable convolution has no bfloat16
        self.dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        self.net = BiRefNet()
        self.net.load_safetensors(str(path))
        self.net = self.net.to(device=device, dtype=self.dtype).eval()
        self.device, self.batch, self.log = device, batch, log

    def look(self, rgb):
        import torch
        import torch.nn.functional as F

        mean, std = (torch.tensor(v, device=rgb.device).view(1, 3, 1, 1) for v in (MEAN, STD))
        with torch.inference_mode():
            x = F.interpolate(rgb.float(), (SIDE, SIDE), mode="bilinear", antialias=True, align_corners=False)
            alpha = self.net(((x - mean) / std).to(self.dtype)).float()
            alpha = F.interpolate(alpha, rgb.shape[-2:], mode="bicubic", antialias=True, align_corners=False)
        return alpha.clamp(0, 1)

    def closely(self, rgb, near=None):
        """One photo, two looks. near: a (H,W) mask of where the subject is, if known (the main person): the outline
        found there is kept and whatever else stands out in the picture is left out."""
        import torch

        alpha = self.look(rgb)
        found = (alpha[0, 0] > 0.5).cpu().numpy()
        box = bounds(found if near is None else near, 0.08 if near is None else 0.15)
        if box is None:
            return alpha
        y0, y1, x0, x1 = box
        if (y1 - y0) * (x1 - x0) > 0.8 * found.size and near is None:
            return alpha
        inside = self.look(rgb[..., y0:y1, x0:x1])
        where = found if near is None else near
        a = inside[0, 0] > 0.5
        # a second look can take something else for the subject: it must agree with the first (or with the mask given)
        if overlap(a, torch.from_numpy(where[y0:y1, x0:x1]).to(a.device)) < 0.6:
            self.log("the closer look at the subject disagreed with the first one; the first is kept")
            return alpha
        out = torch.zeros_like(alpha)
        out[..., y0:y1, x0:x1] = inside
        return out

    def run(self, pictures):
        """Many pictures of one size (an iterable of (H,W,3) uint8 arrays): yields for each its outline (H,W) and the
        subject's colours (H,W,3), uint8. Fewer at a time when the card runs out of memory."""
        import torch

        waiting, source, more = [], iter(pictures), True
        while more or waiting:
            while more and len(waiting) < self.batch:
                try:
                    waiting.append(np.ascontiguousarray(next(source)))
                except StopIteration:
                    more = False
            if not waiting:
                return
            now = waiting[:self.batch]
            try:
                rgb = torch.from_numpy(np.stack(now)).to(self.device).permute(0, 3, 1, 2).float().div(255)
                alpha = self.look(rgb)
                with torch.inference_mode():
                    colours = own_colours(rgb, alpha)
                    alpha = alpha.mul(255).round().to(torch.uint8)[:, 0].cpu().numpy()
                    colours = colours.mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                if self.batch == 1:
                    raise
                self.batch = max(1, self.batch // 2)
                torch.cuda.empty_cache()
                self.log(f"not enough free GPU memory for the outlines; {self.batch} at a time")
                continue
            waiting = waiting[len(now):]
            yield from zip(alpha, colours)
