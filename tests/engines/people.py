"""A jointed mannequin for the tests: 70 points of the skeleton and a skin of points and triangles around them."""

import numpy as np


def order():
    from fdanyone.skeleton.keypoints import KEYPOINT_NAMES

    return {n: i for i, n in enumerate(KEYPOINT_NAMES)}


def skeleton(knee=0.0, hip=0.0, arm=0.2, lean=0.0):
    """(70,3) metres, y up, facing +z, their left at +x, feet on y = 0. knee, hip, lean: angles in radians (a seated
    person: knee = hip = pi/2); arm: how far the arms open."""
    N, p = order(), np.full((70, 3), np.nan)
    turn = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])      # noqa: E731
    shin = turn(hip - knee) @ np.array([0, -0.42, 0])                 # hip bent forward lifts the thigh, the knee folds back
    thigh = turn(-hip) @ np.array([0, -0.43, 0])
    trunk = turn(lean)
    for s, side in ((1, "left"), (-1, "right")):
        h = np.array([0.1 * s, 0.93, 0])
        k = h + thigh
        a = k + np.array([0, shin[1], -shin[2] if hip else shin[2]])
        put = {"hip": h, "knee": k, "ankle": a, "heel": a + [0, -0.07, -0.05], "big-toe-tip": a + [-0.01 * s, -0.07, 0.18],
               "small-toe-tip": a + [0.05 * s, -0.07, 0.14]}
        sh = np.array([0.18 * s, 0.5, 0])
        el = sh + [s * 0.28 * np.sin(arm), -0.28 * np.cos(arm), 0]
        wr = el + [s * 0.25 * np.sin(arm), -0.25 * np.cos(arm), 0.03]
        upper = {"shoulder": sh, "elbow": el, "wrist": wr, "acromion": sh + [0, 0.03, 0], "olecranon": el + [0, 0, -0.03],
                 "cubital-fossa": el + [0, 0, 0.03], "eye": np.array([0.03 * s, 0.7, 0.09]), "ear": np.array([0.075 * s, 0.68, 0])}
        for f, dx in (("thumb", 0.05), ("index", 0.025), ("middle", 0.0), ("ring", -0.02), ("pinky", -0.04)):
            for j, d in (("tip", 0.18), ("first-joint", 0.15), ("second-joint", 0.12), ("third-joint", 0.08)):
                upper[f"{f}-{j}"] = wr + [0, -d, dx]
        put.update({k2: trunk @ v + [0, 0.93, 0] for k2, v in upper.items()})
        for k2, v in put.items():
            p[N[f"{side}-{k2}"]] = v
    p[N["nose"]] = trunk @ [0, 0.66, 0.11] + [0, 0.93, 0]
    p[N["neck"]] = trunk @ [0, 0.53, 0] + [0, 0.93, 0]
    assert np.isfinite(p).all()
    p[:, 1] -= p[:, 1].min()
    return p


BARS = [("left-shoulder", "right-hip", 0.11), ("right-shoulder", "left-hip", 0.11), ("left-shoulder", "right-shoulder", 0.08),
        ("neck", "nose", 0.09)] + [(f"{s}-{a}", f"{s}-{b}", r) for s in ("left", "right") for a, b, r in (
            ("shoulder", "elbow", 0.045), ("elbow", "wrist", 0.035), ("hip", "knee", 0.075), ("knee", "ankle", 0.05),
            ("heel", "big-toe-tip", 0.03))]


def skin(points, rings=8, sides=10):
    """Tubes around the bones: (V,3), (T,3)."""
    N, verts, tris = order(), [], []
    for a, b, r in BARS:
        p, q = points[N[a]], points[N[b]]
        z = (q - p) / np.linalg.norm(q - p)
        x = np.cross(z, [0.3, 0.2, 0.93])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        t = np.linspace(-r / 2, 1 + r / 2, rings)
        ang = np.arange(sides) * 2 * np.pi / sides
        wide = r * np.sqrt(np.clip(1 - np.abs(2 * np.linspace(0, 1, rings) - 1) ** 6, 0.05, 1))
        first = len(verts)
        for i in range(rings):
            for c in ang:
                verts.append(p + (q - p) * t[i] + wide[i] * (np.cos(c) * x + np.sin(c) * y))
        for i in range(rings - 1):
            for j in range(sides):
                k, n = first + i * sides, (j + 1) % sides
                tris += [(k + j, k + n, k + sides + j), (k + n, k + sides + n, k + sides + j)]
    return np.array(verts), np.array(tris)


def filmed_from(yaw, pitch=0.0, distance=3.0, height=1.0, about=(0.0, 0.0, 0.0)):
    """World-to-camera (4,4) of a filming camera around the mannequin: yaw 0 in front of it, 90 at its right hand."""
    a, b = np.radians(yaw), np.radians(pitch)
    look = np.array([about[0], height, about[2]])
    eye = look + distance * np.array([-np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    z = (look - eye) / distance
    x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    w2c = np.eye(4)
    w2c[:3, :3], w2c[:3, 3] = R, -R @ eye
    return w2c


def move(w2c, x):
    return x @ w2c[:3, :3].T + w2c[:3, 3]
