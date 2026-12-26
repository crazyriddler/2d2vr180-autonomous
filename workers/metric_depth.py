"""How far everything in a picture is, in metres: MoGe-3 (Microsoft), and what the engines do with its answers.

``moge_pass`` runs the network once. The rest is NumPy: several passes are joined into one (``combine_passes``), the lens
written in the photo is checked against what the networks see (``lens_choice``), and a depth map gives the way every bit of
surface faces (``normals_from_depth``). Unknown depths (the sky) are NaN.
"""

import warnings

import numpy as np


def moge_pass(model, picture, fov_x, level, flip, refine_steps, device, torch):
    """MoGe-3 on a picture (H,W,3 uint8), or on its mirror image → depth (H,W), normals (H,W,3) or None, its mask, and the
    lens as a 3x3 matrix in pixels. ``fov_x``: the lens in degrees if it is known, else None."""
    h, w = picture.shape[:2]
    x = torch.from_numpy(np.array(picture[:, ::-1] if flip else picture)).to(device).float().div(255).permute(2, 0, 1)
    with torch.no_grad():
        out = model.infer(x, resolution_level=int(level), fov_x=fov_x, use_fp16=device.type == "cuda", refine_steps=int(refine_steps))
    K = out["intrinsics"].float().cpu().numpy() * np.array([[w], [h], [1.0]])                    # MoGe's are for a picture of size 1
    depth = out["depth"].float().cpu().numpy().astype(np.float64)
    mask = out["mask"].cpu().numpy().astype(bool) if "mask" in out else np.ones((h, w), bool)
    normal = out["normal"].float().cpu().numpy().astype(np.float64) if out.get("normal") is not None else None
    if flip:
        depth, mask = depth[:, ::-1], mask[:, ::-1]
        normal = normal[:, ::-1] * np.array([-1.0, 1.0, 1.0]) if normal is not None else None    # x points the other way
    return np.where(mask & np.isfinite(depth) & (depth > 0), depth, np.nan), normal, mask, K


def fov_of(K, w):
    """The horizontal field of view, in degrees, of the lens of a picture ``w`` pixels wide."""
    return float(np.degrees(2 * np.arctan(w / 2 / K[0, 0])))


def log_depth(depth):
    d = np.asarray(depth, np.float64)
    ok = np.isfinite(d) & (d > 0)
    return np.where(ok, np.log(np.where(ok, d, 1.0)), np.nan)


def combine_passes(depths):
    """Several depth maps of the same picture → their median, and how much they differ at each pixel (standard deviation of
    the logarithm; NaN where only one knows). Each is first brought to the size of the first: a pass may come out a little
    nearer or farther as a whole."""
    logs = [log_depth(d) for d in depths]
    if len(logs) == 1:
        return np.exp(logs[0]), np.full_like(logs[0], np.nan)
    for i, x in enumerate(logs[1:], 1):
        both = np.isfinite(logs[0]) & np.isfinite(x)
        if both.sum() > 100:
            logs[i] = x + np.median(logs[0][both] - x[both])
    x = np.stack(logs)
    known = np.isfinite(x).sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                                          # pixels that no pass knows
        median, spread = np.nanmedian(x, 0), np.nanstd(x, 0)
    return np.exp(median), np.where(known > 1, spread, np.nan)


def lens_choice(written, guesses, agree=0.08, off=0.15):
    """Which lens to use → (degrees or None, where it comes from, a note for the log).

    ``written``: the field of view in the photo's EXIF data, or None. ``guesses``: {network: the one it sees, or None}. The
    written one is used unless two networks agree with each other and are both far from it on the same side: that is a photo
    that was zoomed or cropped afterwards. With nothing written: the mean of the first two if they more or less agree, else
    the first."""
    seen = {k: float(v) for k, v in guesses.items() if v and 5 < float(v) < 170}
    said, first = ", ".join(f"{k} {v:.1f}°" for k, v in seen.items()), list(seen.values())[:2]
    apart = abs(first[0] - first[1]) / np.mean(first) if len(first) == 2 else np.inf
    if written:
        written = float(written)
        far = [(v - written) / written for v in seen.values()]
        if apart < agree and (min(far) > off or max(far) < -off):
            mean = float(np.mean(list(seen.values())))
            return mean, "models (EXIF disagreed)", (f"the EXIF lens ({written:.1f}°) disagrees with what the networks see ({said}); "
                                                     f"{mean:.1f}° used (a zoomed or cropped photo?)")
        return written, "EXIF", f"EXIF lens ({written:.1f}°)" + (f", the networks see {said}" if seen else "")
    if not seen:
        return None, "model", "lens estimated by the depth model"
    if apart < 2 * agree:
        return float(np.mean(first)), "models", f"no EXIF: the mean of what the networks see ({said})"
    return first[0], "model", f"no EXIF: {next(iter(seen))}'s lens ({first[0]:.1f}°)"


def normals_from_depth(depth, f):
    """The direction every bit of surface faces (H,W,3; length 1, towards the camera), for a lens of ``f`` pixels centred in
    the picture; NaN where unknown and at the borders."""
    h, w = np.shape(depth)
    u, v = (np.arange(w) + 0.5 - w / 2) / f, (np.arange(h) + 0.5 - h / 2) / f
    p = np.stack(np.broadcast_arrays(u[None], v[:, None], np.ones((h, w))), -1) * np.asarray(depth, np.float64)[..., None]
    across, down = np.full_like(p, np.nan), np.full_like(p, np.nan)
    across[:, 1:-1], down[1:-1] = p[:, 2:] - p[:, :-2], p[2:] - p[:-2]
    n = np.cross(across, down)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return np.where(((n * p).sum(-1) > 0)[..., None], -n, n)
