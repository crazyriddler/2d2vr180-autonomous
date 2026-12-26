"""Pictures on disk: reading, cropping and saving. Files are opened by Python, not by OpenCV, which on Windows cannot open
paths with accents."""

import numpy as np


def read_picture(path):
    """(H,W,3) uint8, turned as its EXIF says."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def fit_side(img, side):
    """The picture with its long side at most ``side`` pixels."""
    from PIL import Image

    h, w = img.shape[:2]
    s = side / max(h, w)
    if s >= 1:
        return img
    return np.asarray(Image.fromarray(img).resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS))


def crop(img, box, size):
    """The part (top, left, height, width) of a (H,W,C) uint8 picture at another size, bicubic without aliasing."""
    import torch

    y, x, h, w = box
    part = torch.from_numpy(np.ascontiguousarray(img[y:y + h, x:x + w])).permute(2, 0, 1)[None].float()
    part = torch.nn.functional.interpolate(part, tuple(size), mode="bicubic", antialias=True, align_corners=False)
    return part[0].round().clamp(0, 255).byte().permute(1, 2, 0).numpy()


def mask_at(mask, shape):
    """A (h,w) bool mask at another size."""
    import cv2

    return cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def save_jpg(path, rgb, quality=97):
    """Colours at full resolution (4:4:4)."""
    import cv2

    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [
        cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    if not ok:
        raise OSError(f"could not encode {path}")
    with open(path, "wb") as f:
        f.write(data.tobytes())


def save_jpg_plain(path, rgb, quality=92):
    """Without OpenCV, for the runtime that does not have it."""
    from PIL import Image

    Image.fromarray(rgb).save(path, quality=quality, subsampling=0)


def save_png(path, grey):
    import cv2

    ok, data = cv2.imencode(".png", grey, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError(f"could not encode {path}")
    with open(path, "wb") as f:
        f.write(data.tobytes())


def load_cutout(stem):
    """``stem``.jpg and ``stem``.png as saved above → (H,W,3) and (H,W) uint8."""
    from PIL import Image

    with Image.open(stem + ".jpg") as rgb, Image.open(stem + ".png") as grey:
        return np.array(rgb.convert("RGB")), np.array(grey.convert("L"))
