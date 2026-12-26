"""A person measured picture by picture, turned into a stage: which way is up, a steady body, and cameras around it.

numpy, scipy and OpenCV only. Frames of reference (metres):
- camera: the filming camera's (OpenCV: x right, y down, z forward);
- stage: y up; the floor (the lowest point of the body in the clip) at y = 0; in the first frame the person stands over
  the origin facing +z, their left hand on the +x side. When the person walks about, the stage goes with them:
  ``offset`` says where it is in each frame.
The cameras around the stage, their distance and lens and the drawings of the skeleton are computed by the released
4DAnyone code (package fdanyone), because they are what its network was trained to understand.
"""

import math

import numpy as np

HEIGHT, WIDTH = 1280, 704       # the pictures of the generated views
DRAWN = (1920, 1056)            # the skeletons are drawn this large and then reduced, like the ones it was trained on

BONES = [(f"{s}-{a}", f"{s}-{b}") for s in ("left", "right") for a, b in (
    ("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"))] + [
    ("left-shoulder", "right-shoulder"), ("left-hip", "right-hip")]
COCO17 = ("nose", "left-eye", "right-eye", "left-ear", "right-ear", "left-shoulder", "right-shoulder", "left-elbow",
          "right-elbow", "left-wrist", "right-wrist", "left-hip", "right-hip", "left-knee", "right-knee", "left-ankle",
          "right-ankle")


def names():
    from fdanyone.skeleton.keypoints import KEYPOINT_NAMES

    return KEYPOINT_NAMES


def at(*which):
    order = {n: i for i, n in enumerate(names())}
    return [order[w] for w in which]


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def middle(points, part):
    """Between the left and the right one of a part (hip, shoulder, ankle…). points (..., 70, 3)."""
    return points[..., at(f"left-{part}", f"right-{part}"), :].mean(-2)


# --------------------------------------------------------------------------------------------- the person in the clip

def main_person(masks, log=lambda s: None):
    """Of everyone in the pictures, one person: the largest and most central, followed through the clip by overlap.
    masks: (F,H,W) bool, all the people. Returns the person's masks and the largest number of people seen at once."""
    from scipy import ndimage

    parts, scores, most = [], [], 0
    h, w = masks.shape[1:]
    for m in masks:
        label, n = ndimage.label(m)
        boxes = ndimage.find_objects(label)
        area = ndimage.sum_labels(m, label, np.arange(1, n + 1)) if n else np.zeros(0)
        keep = [i for i in range(n) if area[i] > 0.05 * area.max() and area[i] > 1e-4 * h * w]
        groups = _one_body([(boxes[i], area[i], i + 1) for i in keep])
        most = max(most, sum(g[1] > 0.15 * max(x[1] for x in groups) for g in groups) if groups else 0)
        parts.append((label, groups))
        scores.append([a * math.exp(-((((b[1].start + b[1].stop) / 2 / w - 0.5) / 0.35) ** 2)) for b, a, _ in groups])
    if not any(scores):
        return None, 0
    start = max(range(len(masks)), key=lambda k: max(scores[k], default=0))
    out = np.zeros_like(masks)

    def pick(k, before):
        label, groups = parts[k]
        best, value = None, 0.0
        for j, (_, area, ids) in enumerate(groups):
            mine = np.isin(label, ids)
            v = scores[k][j] if before is None else (mine & before).sum() / max(1, (mine | before).sum())
            if v > value:
                best, value = mine, v
        return best

    out[start] = pick(start, None)
    for order in (range(start + 1, len(masks)), range(start - 1, -1, -1)):
        before = out[start]
        for k in order:
            found = pick(k, before)
            if found is not None:
                out[k] = before = found
    lost = int((~out.any((1, 2))).sum())
    if lost:
        log(f"the person is not visible in {lost} of {len(masks)} frames")
    return out, most


def _one_body(parts):
    """Pieces of the same body cut by something in front of it (a table, a guitar): one above the other and close.
    parts: (box, area, label) → groups (box, area, labels), the largest first."""
    groups = []
    for box, area, label in sorted(parts, key=lambda p: -p[1]):
        for g in groups:
            (y, x), (gy, gx) = box, g[0]
            shared = min(x.stop, gx.stop) - max(x.start, gx.start)
            gap = max(y.start, gy.start) - min(y.stop, gy.stop)
            if shared > 0.6 * (x.stop - x.start) and gap < 0.15 * (gy.stop - gy.start):
                g[0] = (slice(min(y.start, gy.start), max(y.stop, gy.stop)),
                        slice(min(x.start, gx.start), max(x.stop, gx.stop)))
                g[1] += area
                g[2].append(label)
                break
        else:
            groups.append([box, area, [label]])
    return groups


def only_this_one(alpha, person, others, side=640):
    """The outline of everything that stands out, reduced to the person and what they hold: the pieces that touch them,
    up to half way to the next person. alpha (H,W) uint8; person, others (H,W) bool. Decided at ``side`` pixels."""
    import cv2
    from scipy import ndimage

    h, w = alpha.shape
    k = min(1.0, side / max(h, w))
    small = (max(1, round(w * k)), max(1, round(h * k)))
    solid = cv2.resize(alpha, small, interpolation=cv2.INTER_AREA) > 100
    me, them = (cv2.resize(m.astype(np.uint8), small, interpolation=cv2.INTER_AREA) > 0 for m in (person, others))
    label, _ = ndimage.label(solid)
    mine = np.unique(label[me & solid])
    keep = np.isin(label, mine[mine > 0])
    if not keep.any():
        return np.zeros_like(alpha)
    # soft pixels (hair, blur) belong to the nearest solid piece
    nearest = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    keep = keep[tuple(nearest)]
    if them.any():
        keep &= ndimage.distance_transform_edt(~me) <= ndimage.distance_transform_edt(~them)
    return np.where(cv2.resize(keep.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0, alpha, 0).astype(np.uint8)


# ------------------------------------------------------------------------------------------------- which way is up

def standing(points):
    """Frames (F,) in which the person stands: legs nearly straight and in line with the trunk."""
    hip, knee, ankle, shoulder = (middle(points, p) for p in ("hip", "knee", "ankle", "shoulder"))

    def angle(a, b):
        c = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-9)
        return np.degrees(np.arccos(np.clip(c, -1, 1)))

    return (angle(knee - ankle, hip - knee) < 35) & (angle(shoulder - hip, hip - ankle) < 25)


def body_up(points):
    """A first idea of "up" in the camera's frame, from the body: (direction, how sure in degrees, where from)."""
    shoulder, hip, ankle = (middle(points, p) for p in ("shoulder", "hip", "ankle"))
    up = standing(points)
    if up.mean() > 0.3:
        axis = (shoulder - ankle)[up]
        return unit((axis / np.linalg.norm(axis, axis=1, keepdims=True)).mean(0)), 6.0, "the standing body"
    trunk = unit(np.median(shoulder - hip, axis=0))
    if -trunk[1] > 0.6:
        # seated or crouching: the trunk leans, but cameras are mostly held level: only the tilt is taken from it
        tilt = np.clip(math.atan2(trunk[2], -trunk[1]), -math.radians(35), math.radians(35))
        return np.array([0.0, -math.cos(tilt), math.sin(tilt)]), 15.0, "the trunk"
    return np.array([0.0, -1.0, 0.0]), 20.0, "a level camera"


def vertical(normals, first, sure=15.0):
    """The vertical from the surfaces of the scene: floors, tables and ceilings are level, walls and furniture plumb.
    normals (N,3) in the camera's frame; first: a first idea of up, right within about ``sure`` degrees.
    -> (up, share of the surfaces that agree); up is None when they do not say enough."""
    n = np.asarray(normals, np.float64).reshape(-1, 3)
    n = n[np.isfinite(n).all(1)]
    size = np.linalg.norm(n, axis=1)
    n = n[size > 0.5] / size[size > 0.5][:, None]
    if len(n) < 500:
        return None, 0.0
    up, eye = unit(np.asarray(first, np.float64)), np.eye(3)
    start = up
    # the first idea chooses where the surfaces leave a choice (a single wall), so its pull fades to almost nothing
    for band, pull in ((max(2 * sure, 10), 0.02), (max(1.3 * sure, 8), 0.02), (7, 0.01), (5, 0.005), (5, 0.002), (5, 0.002)):
        c = n @ up
        level = n[np.abs(c) > math.cos(math.radians(min(band, 40)))]
        plumb = n[np.abs(c) < math.sin(math.radians(min(band, 40)))]
        if len(level) + len(plumb) < 0.1 * len(n):
            return None, 0.0
        m = (len(level) * eye - level.T @ level + plumb.T @ plumb) / len(n) + pull * (eye - np.outer(start, start))
        up = np.linalg.eigh(m)[1][:, 0]
        up = up if up @ start > 0 else -up
    c = np.abs(n @ up)
    share = float(((c > math.cos(math.radians(5))) | (c < math.sin(math.radians(5)))).mean())
    # surfaces pointing anywhere agree by chance in 9 % of the cases
    if share < 0.25 or math.degrees(math.acos(min(1.0, up @ start))) > 2.5 * sure:
        return None, share
    return up, share


# --------------------------------------------------------------------------------------------------- a steady body

def _odd(n, most):
    n = min(int(n), most if most % 2 else most - 1)
    return n if n % 2 else n - 1


def smooth(x, seconds, fps):
    """Savitzky-Golay along the first axis: a parabola fitted to every stretch of ``seconds``."""
    from scipy.signal import savgol_filter

    window = _odd(round(seconds * fps) | 1, len(x))
    return savgol_filter(x, window, 2, axis=0, mode="interp") if window >= 5 else x


def running_median(x, n):
    from scipy.ndimage import median_filter

    return median_filter(x, size=(n,) + (1,) * (x.ndim - 1), mode="nearest")


def steady(points, surface, fps):
    """Measured frame by frame, a body changes size, trembles and jumps back and forth. Here:
    - it gets one size: scaling a frame's body about the camera does not change the picture;
    - frames whose pose jumps away and comes back take the pose between their neighbours;
    - pose and place in the picture are smoothed over 0.3 s, the distance (the least certain) over 1 s.
    points (F,70,3), surface (F,V,3), camera's frame. Returns both and a report."""
    if len(points) < 5:
        return points, surface, {}
    a, b = at(*(p for p, _ in BONES)), at(*(q for _, q in BONES))
    length = np.linalg.norm(points[:, a] - points[:, b], axis=-1)
    size = np.median(length / np.median(length, axis=0), axis=1)[:, None, None]
    points, surface = points / size, surface / size
    root = middle(points, "hip")
    pose, skin = points - root[:, None], surface - root[:, None]

    away = np.linalg.norm(pose - running_median(pose, 7), axis=-1).mean(1)
    bad = away > max(0.08, 5 * np.median(away))
    if bad.any() and bad.mean() < 0.3:
        good = np.flatnonzero(~bad)
        for k in np.flatnonzero(bad):
            i = np.searchsorted(good, k)
            lo, hi = good[max(0, i - 1)], good[min(i, len(good) - 1)]
            t = 0.0 if hi == lo else (k - lo) / (hi - lo)
            for x in (pose, skin, root):
                x[k] = (1 - t) * x[lo] + t * x[hi]
    else:
        bad[:] = False
    place = smooth(root[:, :2] / root[:, 2:], 0.3, fps)
    far = np.exp(smooth(running_median(np.log(root[:, 2:]), 5), 1.0, fps))
    root = np.concatenate([place * far, far], 1)[:, None]
    report = {"size_changed_pct": round(100 * float(np.abs(size - 1).max()), 1), "frames_repaired": int(bad.sum())}
    return smooth(pose, 0.3, fps) + root, smooth(skin, 0.3, fps) + root, report


# ---------------------------------------------------------------------------------------------------- the stage

class Stage:
    """Where the stage is: ``x_stage = R @ x_camera + t - offset[frame]``."""

    def __init__(self, points, surface, up, fps):
        """points (F,70,3) and surface (F,V,3) in the camera's frame; up: (3,) in the camera's frame."""
        up = unit(np.asarray(up, np.float64))
        left = sum(points[0, a] - points[0, b] for a, b in (at("left-hip", "right-hip"), at("left-shoulder", "right-shoulder")))
        left = left - (left @ up) * up
        if np.linalg.norm(left) < 1e-3:                 # seen from above or below, or lying down: facing the camera
            left = np.array([1.0, 0, 0]) - up[0] * up
        left = unit(left)
        self.R = np.stack([left, up, np.cross(left, up)])
        root = middle(points, "hip") @ self.R.T
        floor = float((surface @ self.R[1]).min())
        self.t = -np.array([root[0, 0], floor, root[0, 2]])
        path = (root + self.t)[:, [0, 2]]
        self.offset = np.zeros((len(points), 3))
        travel = float(np.percentile(np.linalg.norm(path - path.mean(0), axis=1), 95))
        self.follows = travel > 0.2                     # less than that stays inside the pictures (whole_body)
        if self.follows:                                # the cameras go along, without copying every step
            self.offset[:, [0, 2]] = smooth(path, 1.5, fps) - path[0]
        self.travel = travel

    def place(self, x):
        """From the camera's frame to the stage; x (F,N,3)."""
        return x @ self.R.T + self.t - self.offset[:, None]

    def camera(self, frame):
        """The filming camera on the stage: world-to-camera (4,4)."""
        w2c = np.eye(4)
        w2c[:3, :3] = self.R.T
        w2c[:3, 3] = -self.R.T @ (self.t - self.offset[frame])
        return w2c

    def eye(self, frame=0):
        return self.t - self.offset[frame]


def around(eye, centre):
    """Degrees around the person at which something is: 0 in front of them (+z), 90 at their right hand (-x)."""
    d = np.asarray(eye, np.float64) - np.asarray(centre, np.float64)
    return math.degrees(math.atan2(-d[0], d[2]))


# ------------------------------------------------------------------------------------------- the cameras around it

def plan(per_layer, pitches, span, source_yaw):
    """Which views to make. span 360: a ring that starts in front of the person; less: an arc centred on the filming
    camera, both ends included. Returns fdanyone's ViewPlan."""
    from fdanyone.views import resolve_view_plan

    if span >= 360:
        start, total = 0, 360
    else:
        total = min(360, round(span * per_layer / max(1, per_layer - 1)))
        start = round(source_yaw - span / 2)
    return resolve_view_plan(views_per_layer=int(per_layer), layer_pitches=tuple(int(p) for p in pitches),
                             start_yaw=int(start), yaw_span=int(total))


def project(points, K):
    """(F,N,3) in the camera's frame → pixels (F,N,2)."""
    z = np.maximum(points[..., 2:], 1e-6)
    return points[..., :2] / z * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def cameras(on_stage, surface_on_stage, in_camera, seen, K, outlines, view_plan):
    """The rig: distance, height and lens that show the same part of the body as the filming camera did (all of it, or
    from the waist up…), then the cameras of the plan and the ones of its first round (the proposals).
    on_stage (F,70,3), surface_on_stage (F,V,3); in_camera (F,70,3): the same body before the camera; seen (F,70,3): as
    measured, before smoothing; K (3,3); outlines (F,H,W) uint8. → (targets, proposals, notes)"""
    from fdanyone.config import CAMERA, CameraConfig
    from fdanyone.geometry.cameras import camera_grid, camera_ring, reference_intrinsics
    from fdanyone.geometry.framing import analyze_input_framing, solve_clip_framing

    found = project(seen[:, at(*COCO17)], K)
    found = np.concatenate([found, np.ones((*found.shape[:2], 1))], 2)
    seen_as = analyze_input_framing(in_camera, names(), K, found, outlines)
    centre = surface_on_stage.mean(1).mean(0)
    left = sum(on_stage[0, a] - on_stage[0, b] for a, b in (at("left-hip", "right-hip"), at("left-shoulder", "right-shoulder")))
    left = left[[0, 2]] / max(np.linalg.norm(left[[0, 2]]), 1e-9)
    front = np.array([left[1], 0.0, -left[0]])          # the convention of the released code: pointing at their back
    common = {"front_direction": front, "image_height": HEIGHT, "image_width": WIDTH}

    def ring(radius, height, pitch, K, layer=0):
        c = np.array([centre[0], height, centre[2]])
        return camera_ring(center=c, K=K, radius=radius, target_height=height, layer_index=layer,
                           camera_id_offset=layer * CAMERA.count, spec=CameraConfig(CAMERA.count, float(pitch)), **common)

    levels = tuple(dict.fromkeys((*view_plan.layer_pitches, int(CAMERA.pitch_degrees))))
    plain = reference_intrinsics(HEIGHT, WIDTH)
    framing = solve_clip_framing(on_stage, names(), seen_as, lambda radius, height: tuple(
        c for i, p in enumerate(levels) for c in ring(radius, height, p, plain, i)), WIDTH / HEIGHT)
    lens = reference_intrinsics(HEIGHT, WIDTH, focal_normalized=framing.focal_normalized)

    def grid(radius, height):
        return camera_grid(center=np.array([centre[0], height, centre[2]]), K=lens, radius=radius, target_height=height,
                           views_per_layer=view_plan.views_per_layer, layer_pitches=view_plan.layer_pitches,
                           start_yaw=view_plan.start_yaw, yaw_span=view_plan.yaw_span, **common)

    radius, height, notes = framing.radius, framing.target_height, framing.to_dict()
    if seen_as.label == "full_body":
        radius, height = whole_body(surface_on_stage, grid, radius, height)
        notes.update(radius=radius, target_height=height, released_radius=framing.radius)
    first = ()
    if view_plan.enable_rcp:
        full = ring(radius, height, CAMERA.pitch_degrees, lens)
        first = tuple(full[i] for i in view_plan.rcp_camera_ids)
    return grid(radius, height), first, notes


def whole_body(surface, grid, radius, height, margin=0.03, most=1.3):
    """Aims lower or steps back as much as needed for the whole body to stay inside every picture. The released framing
    looks at a point 1 m high from the distance at which the body fills 80 % of the picture: it cuts the feet of those
    who sit, and the hands of those who move sideways. surface (F,V,3); grid: (radius, height) → cameras."""
    some = surface[np.unique(np.linspace(0, len(surface) - 1, 24).astype(int))][:, ::max(1, surface.shape[1] // 1500)]
    first = radius
    for _ in range(12):
        lo, hi = [], []
        for c in grid(radius, height):
            w2c = np.asarray(c.world_to_camera)
            xy = project(some @ w2c[:3, :3].T + w2c[:3, 3], np.asarray(c.K)) / [WIDTH, HEIGHT]
            lo.append(np.percentile(xy.min(1), 4, axis=0))
            hi.append(np.percentile(xy.max(1), 96, axis=0))
        (left, top), (right, bottom) = np.min(lo, 0), np.max(hi, 0)
        metre = np.asarray(c.K)[1][1] / radius / HEIGHT                 # how much of the picture's height it takes
        room = 1 - 2 * margin
        step = max((bottom - top) / room, (0.5 - left) / (room / 2), (right - 0.5) / (room / 2))
        low, high = bottom - (1 - margin), margin - top
        if step <= 1.002 and low <= 0.002 and high <= 0.002 or radius >= most * first and step > 1:
            break
        height -= (low if low > 0 and low > high else -high if high > 0 else 0) / metre
        radius = min(most * first, radius * max(1.0, step))
    return float(radius), float(height)


def as_record(camera):
    """An fdanyone Camera as plain numbers."""
    return {"id": camera.camera_id, "yaw": camera.yaw_degrees, "pitch": camera.pitch_degrees,
            "K": [list(r) for r in camera.K], "w2c": [list(r) for r in camera.world_to_camera],
            "width": camera.image_width, "height": camera.image_height}


def draw(points, record, body_height):
    """The skeletons seen by a camera, as the network was trained to read them. points (F,70,3) on the stage →
    a function(frame) → (1920,1056,3) uint8, to be reduced to 1280x704."""
    import cv2
    from fdanyone.skeleton.renderer import projected_body_scales, render_goliath40

    K, w2c = np.asarray(record["K"]), np.asarray(record["w2c"])
    cam = points.astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    depth = cam[..., 2].astype(np.float32)
    flat = cam @ K.T
    xy = (flat[..., :2] / np.maximum(flat[..., 2:], 1e-8)).astype(np.float32)
    scale = projected_body_scales(depth, names(), body_height, float(np.sqrt(K[0, 0] * K[1, 1])))
    score = np.ones(len(names()), np.float32)

    def frame(i):
        picture = render_goliath40(xy[i], depth[i], score, canvas_height=HEIGHT, canvas_width=WIDTH,
                                   output_height=DRAWN[0], output_width=DRAWN[1], body_scale_px=float(scale[i]))
        # upstream keeps them as video, with colours at half resolution
        return cv2.cvtColor(cv2.cvtColor(picture, cv2.COLOR_RGB2YUV_I420), cv2.COLOR_YUV2RGB_I420)

    return frame


# ------------------------------------------------------------------------------------ the filmed picture, cropped

def source_crops(outlines, fps):
    """The part of each frame the network sees: the shape of its pictures (1280x704) around the person. One crop for the
    clip when they stay in place, else one of fixed size that goes with them. outlines (F,H,W) uint8 → [Crop] * F."""
    from dataclasses import replace

    from fdanyone.geometry.crop import crop_from_bounds, mask_bounds

    h, w = outlines.shape[1:]

    def crop(mask):
        return crop_from_bounds(bounds=mask_bounds(mask, 0.05), image_height=h, image_width=w, output_height=HEIGHT,
                                output_width=WIDTH, margins=(0.04,) * 4, allow_upscale=True)

    whole = crop(outlines)
    each = [crop(m[None]) for m in outlines]
    seen = [m.any() for m in outlines]
    tall = np.array([c.height for c, s in zip(each, seen) if s])
    if not len(tall) or whole.height <= 1.3 * np.percentile(tall, 95):
        return [whole] * len(outlines)
    # the largest crop needed, following the middle of the person smoothly
    height = int(min(tall.max(), h, w * HEIGHT / WIDTH))
    width = max(1, min(w, round(height * WIDTH / HEIGHT)))
    know = np.flatnonzero(seen)
    mid = np.array([[each[k].top + each[k].height / 2, each[k].left + each[k].width / 2] for k in know])
    mid = np.stack([np.interp(np.arange(len(outlines)), know, mid[:, i]) for i in (0, 1)], 1)
    mid = smooth(mid, 1.0, fps)
    top = np.clip(np.round(mid[:, 0] - height / 2), 0, h - height).astype(int)
    left = np.clip(np.round(mid[:, 1] - width / 2), 0, w - width).astype(int)
    return [replace(whole, top=int(t), left=int(x), height=height, width=width) for t, x in zip(top, left)]


def silhouette(surface, faces, K, w2c, height, width):
    """The outline of the body's surface seen by a camera (H,W) bool. surface (V,3), faces (N,3)."""
    import cv2

    cam = surface @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2:]
    xy = cam[:, :2] / np.maximum(z, 1e-6) * np.array([K[0][0], K[1][1]]) + np.array([K[0][2], K[1][2]])
    tri = xy[faces]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    ok = (z[faces][..., 0] > 0.05).all(1) & (np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-3)
    ok &= (np.abs(tri) < 1e4).all((1, 2))
    out = np.zeros((height, width), np.uint8)
    for t in np.round((tri[ok] - 0.5) * 16).astype(np.int32):       # OpenCV counts from the centre of the first pixel
        cv2.fillConvexPoly(out, t, 1, shift=4)
    return out > 0


def rough_outline(surface, record, side=320):
    """About where a camera sees the body, quickly: the points of its skin, joined. (h,w) bool, ``side`` pixels high."""
    import cv2

    k, K, w2c = side / record["height"], np.asarray(record["K"]), np.asarray(record["w2c"])
    out = np.zeros((side, round(record["width"] * k)), np.uint8)
    cam = surface @ w2c[:3, :3].T + w2c[:3, 3]
    xy = np.floor(project(cam[cam[:, 2] > 0.05], K) * k)
    x, y = xy[(xy >= 0).all(1) & (xy[:, 0] < out.shape[1]) & (xy[:, 1] < side)].astype(int).T
    out[y, x] = 1
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                            borderType=cv2.BORDER_REPLICATE) > 0
