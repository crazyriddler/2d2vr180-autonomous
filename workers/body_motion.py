"""How the splats of a person move: with the body (2D2VR 3.0).

The body model gives the skin of the person in every frame. ``handles`` picks about a thousand points on it, closer together
on hands and face, and follows how each one moves and turns. A splat hangs from the handles nearest to it along the skin (a
hand that rests on a leg stays a hand) and goes where they go. Clothes, hair and what the body model got wrong are
learned as small corrections of the handles, smooth in time, that keep neighbours together (``Motion``).
"""

import numpy as np


# ------------------------------------------------------------------------------------ the handles (numpy, body_worker)

def handles(surface, faces, count=1200, near=8):
    """surface (F,V,3), faces (T,3) → {"rest": frame the splats are kept in, "place" (F,M,3) and "turn" (F,M,4) of each
    handle, "nodes" (V,near) handles nearest to each point of the skin along it, "along" (V,near) how far, in metres,
    "links" (M,6) the nearest other handles}."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    surface = np.asarray(surface, np.float64)
    still = surface[len(surface) // 2]
    pairs = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
    length = np.maximum(np.linalg.norm(still[pairs[:, 0]] - still[pairs[:, 1]], axis=1), 1e-6)
    V = len(still)
    spacing = np.zeros(V)
    for end in (0, 1):
        np.add.at(spacing, pairs[:, end], length)
    spacing /= np.maximum(np.bincount(pairs.ravel(), minlength=V), 1)
    # farthest points first; where the skin is finer (hands, face) distances count more
    fine = np.sqrt(np.clip(spacing / np.median(spacing), 0.2, 5))
    count = min(count, V)
    pick, best = [int(np.argmax(still[:, 1]))], np.full(V, np.inf)
    while len(pick) < count:
        d = np.linalg.norm(still - still[pick[-1]], axis=1) / (0.5 * (fine + fine[pick[-1]]))
        best = np.minimum(best, d)
        pick.append(int(np.argmax(best)))
    pick = np.array(pick)

    graph = coo_matrix((length, (pairs[:, 0], pairs[:, 1])), shape=(V, V)).tocsr()
    along = dijkstra(graph, directed=False, indices=pick, limit=0.4).astype(np.float32)             # (M,V)
    apart = ~np.isfinite(along)                                     # another piece of the mesh, or too far along it
    if apart.any():
        straight = np.linalg.norm(still[pick][:, None] - still[None], axis=2).astype(np.float32)
        along = np.where(apart, straight + 1.0, along)
    near = min(near, count)
    nodes = np.argpartition(along, near - 1, axis=0)[:near].T
    far = np.take_along_axis(along.T, nodes, 1)
    order = np.argsort(far, 1)
    nodes, far = np.take_along_axis(nodes, order, 1), np.take_along_axis(far, order, 1)

    between = along[:, pick].copy()
    np.fill_diagonal(between, np.inf)
    links = np.argsort(between, 1)[:, :6]
    rest = most_open(surface[:, pick], along[:, pick])
    patch = np.argpartition(along, min(23, V - 1), axis=1)[:, :24]                                   # (M,24) skin around each
    place, turn = np.empty((len(surface), count, 3)), np.empty((len(surface), count, 4))
    a = surface[rest][patch]
    middle = a.mean(1)
    for f, s in enumerate(surface):
        b = s[patch]
        R = kabsch(a - middle[:, None], b - b.mean(1, keepdims=True))
        place[f], turn[f] = b.mean(1), quaternion(R)
    for f in range(1, len(turn)):                                   # the same sign from frame to frame
        turn[f] *= np.where((turn[f] * turn[f - 1]).sum(1, keepdims=True) < 0, -1, 1)
    return {"rest": rest, "place": place.astype(np.float32), "turn": turn.astype(np.float32),
            "nodes": nodes.astype(np.int32), "along": far.astype(np.float32), "links": links.astype(np.int32)}


def most_open(points, along):
    """The frame in which parts that are far apart along the skin touch least. points (F,M,3)."""
    some = np.arange(0, points.shape[1], max(1, points.shape[1] // 400))
    far = along[np.ix_(some, some)] > 0.3
    touch = [((np.linalg.norm(p[some][:, None] - p[some][None], axis=2) < 0.07) & far).sum() for p in points]
    centre = np.abs(np.arange(len(points)) - len(points) // 2)
    return int(np.lexsort((centre, touch))[0])


def kabsch(a, b):
    """Rotations (N,3,3) that take the point sets a (N,P,3) onto b, both centred."""
    U, _, Vt = np.linalg.svd(np.einsum("npi,npj->nij", a, b))
    flip = np.ones((len(a), 3))
    flip[:, 2] = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    return np.einsum("nji,nj,nkj->nik", Vt, flip, U)


def quaternion(R):
    """Rotations (N,3,3) → quaternions, w first."""
    m = np.asarray(R)
    t = np.stack([1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
                  1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], 1)
    k = t.argmax(1)
    yz, zx, xy = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    pxy, pzx, pyz = m[:, 1, 0] + m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] + m[:, 1, 2]
    rows = np.stack([np.stack([t[:, 0], yz, zx, xy], 1), np.stack([yz, t[:, 1], pxy, pzx], 1),
                     np.stack([zx, pxy, t[:, 2], pyz], 1), np.stack([xy, pzx, pyz, t[:, 3]], 1)], 1)
    q = rows[np.arange(len(m)), k]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# --------------------------------------------------------------------------------------------- the motion (PyTorch)

def turned(q, v):
    """The vectors v (…,3) turned by the unit quaternions q (…,4)."""
    import torch

    w, u = q[..., :1], q[..., 1:]
    c = 2 * torch.linalg.cross(u, v, dim=-1)
    return v + w * c + torch.linalg.cross(u, c, dim=-1)


def after(a, b):
    """The turn b followed by the turn a."""
    import torch

    aw, bw, av, bv = a[..., :1], b[..., :1], a[..., 1:], b[..., 1:]
    return torch.cat([aw * bw - (av * bv).sum(-1, keepdim=True), aw * bv + bw * av + torch.linalg.cross(av, bv, dim=-1)], -1)


def small_turn(r):
    """Rotation vectors (…,3), radians → unit quaternions."""
    import torch

    a2 = (r * r).sum(-1, keepdim=True)
    w = 1 - a2 / 8 + a2 * a2 / 384
    return torch.nn.functional.normalize(torch.cat([w, r * (0.5 - a2 / 48)], -1), dim=-1)


def spline(position, count):
    """Cubic B-spline: the four control values around ``position`` (in control steps) and their weights."""
    k = min(int(position), max(0, count - 2))
    u = position - k
    weights = ((1 - u) ** 3 / 6, (3 * u ** 3 - 6 * u * u + 4) / 6, (-3 * u ** 3 + 3 * u * u + 3 * u + 1) / 6, u ** 3 / 6)
    return [(min(max(k + i - 1, 0), count - 1), w) for i, w in enumerate(weights)]


class Motion:
    """The handles in time, with their corrections. ``real``: the pictures of the filming camera get corrections of their
    own (the body model is a centimetre or two off, and the generated views follow the body model, not the film)."""

    STEP, REAL_STEP = 4, 8              # frames between the values of a correction

    def __init__(self, data, device, torch):
        self.torch = torch
        t = lambda x, d=torch.float32: torch.as_tensor(np.asarray(x), dtype=d, device=device)        # noqa: E731
        self.place, self.turn, self.rest = t(data["place"]), t(data["turn"]), int(data["rest"])
        self.nodes, self.along = t(data["nodes"], torch.long), t(data["along"])
        self.frames, M = self.place.shape[:2]
        self.home = self.place[self.rest]
        # neighbours among the handles, to keep them together
        self.links = t(data["links"], torch.long)
        self.span = (self.home[self.links] - self.home[:, None])
        self.size = self.span.norm(dim=-1).clamp(min=2e-3)
        # one tensor per value in time: a frame only touches the values around it
        self.learned = {name: [torch.zeros(M, 3, device=device, requires_grad=True) for _ in range(self.count(step))]
                        for name, step in (("shift", self.STEP), ("spin", self.STEP), ("real_shift", self.REAL_STEP),
                                           ("real_spin", self.REAL_STEP))}

    def count(self, step):
        return 1 if self.frames == 1 else (self.frames - 2) // step + 2

    def _learned(self, name, frame, step):
        value = self.learned[name]
        return sum(value[k] * w for k, w in spline(frame / step, len(value)))

    def at(self, frame, real=False):
        """Where the handles are and how they have turned at a frame: (M,3), (M,4), and the corrections alone."""
        shift, spin = self._learned("shift", frame, self.STEP), self._learned("spin", frame, self.STEP)
        if real:
            shift = shift + self._learned("real_shift", frame, self.REAL_STEP)
            spin = spin + self._learned("real_spin", frame, self.REAL_STEP)
        extra = small_turn(spin)
        return self.place[frame] + shift, after(extra, self.turn[frame]), (shift, extra)

    def strain(self, frame, extra):
        """How much the corrections pull neighbours apart, for their distance (0 when all move as one)."""
        shift, spin = extra
        side = turned(self.turn[frame][:, None], self.span)
        pull = turned(spin[:, None], side) - side + shift[:, None] - shift[self.links]
        return (pull / self.size[..., None]).square().sum(-1).mean()

    def bind(self, x, skin, frame):
        """Hangs points (N,3), given at a frame, from the skin (V,3) of that frame. → handles (N,6), weights (N,6), the
        points in the rest frame (N,3), how far from the skin they are (N,)."""
        torch = self.torch
        nodes, weights, far = [], [], []
        for part in x.split(4096):
            d, v = torch.cdist(part, skin).min(1)
            n, a = self.nodes[v][:, :6], self.along[v][:, :6]
            wide = a[:, min(2, a.shape[1] - 1)].clamp(min=0.005) + 0.5 * d      # far from the skin: more of the body
            w = torch.exp(-0.5 * (a / wide[:, None]) ** 2)
            nodes.append(n)
            weights.append(w / w.sum(1, keepdim=True))
            far.append(d)
        nodes, weights, far = torch.cat(nodes), torch.cat(weights), torch.cat(far)
        with torch.no_grad():
            A, b = self._blend(nodes, weights, self.place[frame], self.turn[frame])
            torn = torch.linalg.det(A) < 0.2                    # its handles turn opposite ways: only the nearest one
            if torn.any():
                weights[torn] = torch.eye(weights.shape[1], device=x.device)[0]
                A, b = self._blend(nodes, weights, self.place[frame], self.turn[frame])
            home = torch.linalg.solve(A, (x - b)[..., None])[..., 0]
        return nodes, weights, home, far

    def _blend(self, nodes, weights, place, turn):
        """The movement of each point: a (3,3) matrix, nearly a rotation, and a shift."""
        from gs_render import rotation

        R = rotation(turn)
        t = place - (R @ self.home[..., None])[..., 0]
        return (R[nodes] * weights[..., None, None]).sum(1), (t[nodes] * weights[..., None]).sum(1)

    def carry(self, home, quats, nodes, weights, place, turn):
        """Splats from the rest frame to where the handles are: centres (N,3) and turns (N,4)."""
        torch = self.torch
        A, b = self._blend(nodes, weights, place, turn)
        q = turn[nodes]
        q = q * torch.where((q * q[:, :1]).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        q = torch.nn.functional.normalize((q * weights[..., None]).sum(1), dim=-1)
        return (A @ home[..., None])[..., 0] + b, after(q, torch.nn.functional.normalize(quats, dim=-1))
