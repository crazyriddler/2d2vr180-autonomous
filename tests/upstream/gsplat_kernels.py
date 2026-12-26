"""The kernels that gsplat 1.5.3 runs on the graphics card to draw one picture, on the CPU: with them its own Python code
(gsplat.rasterization, with its checks and its gradients) works without CUDA. Slow, and only for one camera at a time.

They follow gsplat/cuda/csrc: ProjectionEWA3DGSPacked.cu, IntersectTile.cu, RasterizeToPixels3DGSFwd.cu and ...Bwd.cu, and the
order of the arguments of gsplat/cuda/include/Ops.h.
"""

import math

import torch

LEAST = 1 / 255


def project(means, quats, scales, w2c, K, width, height, eps2d):
    """Centres in pixels, depths, inverse of the covariances and the covariances' diagonal."""
    w, x, y, z = (quats / quats.norm(dim=-1, keepdim=True)).unbind(-1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                     2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)
    cov = w2c[:3, :3] @ R @ torch.diag_embed(scales ** 2) @ R.mT @ w2c[:3, :3].T
    x, y, z = (means @ w2c[:3, :3].T + w2c[:3, 3]).unbind(-1)
    (fx, cx), (fy, cy) = (K[0, 0], K[0, 2]), (K[1, 1], K[1, 2])
    tx = torch.minimum((width - cx) / fx + 0.15 * width / fx, torch.maximum(-cx / fx - 0.15 * width / fx, x / z))
    ty = torch.minimum((height - cy) / fy + 0.15 * height / fy, torch.maximum(-cy / fy - 0.15 * height / fy, y / z))
    J = torch.stack([fx / z, 0 * z, -fx * tx / z, 0 * z, fy / z, -fy * ty / z], -1).view(-1, 2, 3)
    flat = J @ cov @ J.mT + eps2d * torch.eye(2, dtype=means.dtype)
    inverse = torch.linalg.inv(flat)
    return (torch.stack([fx * x / z + cx, fy * y / z + cy], -1), z, torch.stack([inverse[:, 0, 0], inverse[:, 0, 1], inverse[:, 1, 1]], -1),
            flat.diagonal(dim1=1, dim2=2))


def add_up(means2d, conics, colors, opacities, width, height, size, offsets, flatten_ids):
    """Tile by tile, every pixel from front to back → colours (H,W,D), what does not get through (H,W,1)."""
    rows, cols = offsets.shape[-2:]
    starts = [*offsets.view(-1).tolist(), len(flatten_ids)]
    colour = torch.zeros(height, width, colors.shape[1], dtype=colors.dtype)
    cover = torch.zeros(height, width, 1, dtype=colors.dtype)
    for t in range(rows * cols):
        g = flatten_ids[starts[t]:starts[t + 1]].long()
        if not len(g):
            continue
        top, left = t // cols * size, t % cols * size
        y, x = (torch.arange(a, min(a + size, most), dtype=colors.dtype) + 0.5 for a, most in ((top, height), (left, width)))
        dx, dy = means2d[g, 0][:, None, None] - x[None, None], means2d[g, 1][:, None, None] - y[None, :, None]
        p, q, s = conics[g][:, :, None, None].unbind(1)
        a = (opacities[g][:, None, None] * torch.exp(-0.5 * (p * dx * dx + s * dy * dy) - q * dx * dy)).clamp(max=0.999)
        a = torch.where(a < LEAST, 0.0, a)
        with torch.no_grad():
            done = ((a > 0) & ((1 - a).cumprod(0) <= 1e-4)).cummax(0).values          # and the one that ends it is not drawn
        a = torch.where(done, 0.0, a)
        left_over = (1 - a).cumprod(0)
        weight = a * torch.cat([torch.ones_like(a[:1]), left_over[:-1]])
        where = slice(top, top + len(y)), slice(left, left + len(x))
        colour[where] = torch.einsum("nyx,nd->yxd", weight, colors[g])
        cover[where] = 1 - left_over[-1][..., None]
    return colour, cover


def back(function, inputs, gradients):
    """The gradients of a function's outputs, taken back to its inputs."""
    leaves = [x.detach().clone().requires_grad_() for x in inputs]
    with torch.enable_grad():
        live = [(out, g) for out, g in zip(function(*leaves), gradients) if out.requires_grad]                 # none if nothing is drawn
        got = torch.autograd.grad([o for o, _ in live], leaves, [g for _, g in live], allow_unused=True) if live else [None] * len(leaves)
    return [torch.zeros_like(x) if g is None else g for x, g in zip(inputs, got)]


class Kernels:
    """What gsplat.cuda._backend._C is."""

    PINHOLE = "pinhole"
    CameraModelType = type("CameraModelType", (), {"PINHOLE": "pinhole"})
    called = {}

    @classmethod
    def count(cls, name, *tensors):
        cls.called[name] = cls.called.get(name, 0) + 1
        assert all(t is None or t.is_contiguous() for t in tensors), f"{name}: a tensor that is not contiguous"        # CHECK_INPUT

    @classmethod
    def projection_ewa_3dgs_packed_fwd(cls, means, covars, quats, scales, opacities, viewmats, Ks, width, height, eps2d, near, far,
                                       radius_clip, calc_compensations, camera_model):
        cls.count("project", means, quats, scales, opacities, viewmats, Ks)
        assert covars is None and not calc_compensations and camera_model == "pinhole" and viewmats.shape == (1, 4, 4) and Ks.shape == (1, 3, 3)
        at, z, conics, var = project(means, quats, scales, viewmats[0], Ks[0], width, height, eps2d)
        reach = (2 * torch.log((opacities / LEAST).clamp(min=1))).sqrt().clamp(max=3.33)
        r = torch.ceil(reach[:, None] * var.sqrt())
        size = torch.tensor([width, height])
        ok = (z >= near) & (z <= far) & (opacities >= LEAST) & (r > radius_clip).any(1) & (at + r > 0).all(1) & (at - r < size).all(1)
        g = ok.nonzero()[:, 0]
        return torch.tensor([0, len(g)], dtype=torch.int32), g * 0, g * 0, g, r[g].int(), at[g], z[g], conics[g], None

    @classmethod
    def projection_ewa_3dgs_packed_bwd(cls, means, covars, quats, scales, viewmats, Ks, width, height, eps2d, camera_model, batch_ids,
                                       camera_ids, gaussian_ids, conics, compensations, v_means2d, v_depths, v_conics, v_compensations,
                                       viewmats_requires_grad, sparse_grad):
        cls.count("project back", means, quats, scales, viewmats, Ks, v_means2d, v_depths, v_conics)
        assert covars is None and compensations is None and not sparse_grad
        v = back(lambda m, q, s, w: [x[gaussian_ids] for x in project(m, q, s, w[0], Ks[0], width, height, eps2d)[:3]],
                 (means, quats, scales, viewmats), (v_means2d, v_depths, v_conics))
        return v[0], None, v[1], v[2], v[3] if viewmats_requires_grad else None

    @classmethod
    def intersect_tile(cls, means2d, radii, depths, image_ids, gaussian_ids, I, size, cols, rows, sort, segmented):        # noqa: E741
        cls.count("tiles", means2d, radii, depths, image_ids, gaussian_ids)
        assert I == 1 and sort and not segmented and radii.dtype == torch.int32 and image_ids.dtype == torch.int64
        low = torch.floor((means2d - radii) / size).long().clamp(min=0)
        high = torch.ceil((means2d + radii) / size).long().clamp(min=0)
        most = torch.tensor([cols, rows])
        low, high = torch.minimum(low, most), torch.minimum(high, most)
        each = (high - low).prod(1)
        g = torch.repeat_interleave(torch.arange(len(each)), each)
        k = torch.arange(len(g)) - (each.cumsum(0) - each)[g]
        wide = (high - low)[g, 0]
        tile = (low[g, 1] + k // wide.clamp(min=1)) * cols + low[g, 0] + k % wide.clamp(min=1)
        ids = (tile << 32) | (depths.float().contiguous().view(torch.int32).long() & 0xFFFFFFFF)[g]
        ids, order = ids.sort(stable=True)
        return each.int(), ids, g[order].int()

    @classmethod
    def intersect_offset(cls, isect_ids, I, cols, rows):                                                                   # noqa: E741
        cls.count("offsets", isect_ids)
        counts = torch.bincount(isect_ids >> 32, minlength=cols * rows)
        return (counts.cumsum(0) - counts).int().view(I, rows, cols)

    @classmethod
    def rasterize_to_pixels_3dgs_fwd(cls, means2d, conics, colors, opacities, backgrounds, masks, width, height, size, offsets, flatten_ids):
        cls.count("add up", means2d, conics, colors, opacities, offsets, flatten_ids)
        assert backgrounds is None and masks is None and colors.shape[1] in (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64)
        assert offsets.shape == (1, math.ceil(height / size), math.ceil(width / size)) and len(means2d) == len(conics) == len(colors) == len(opacities)
        colour, cover = add_up(means2d, conics, colors, opacities, width, height, size, offsets, flatten_ids)
        return colour[None], cover[None], torch.zeros(1, height, width, dtype=torch.int32)

    @classmethod
    def rasterize_to_pixels_3dgs_bwd(cls, means2d, conics, colors, opacities, backgrounds, masks, width, height, size, offsets, flatten_ids,
                                     alphas, last_ids, v_colors, v_alphas, absgrad):
        cls.count("add up back", v_colors, v_alphas)
        assert not absgrad
        v = back(lambda *a: add_up(*a, width, height, size, offsets, flatten_ids), (means2d, conics, colors, opacities), (v_colors[0], v_alphas[0]))
        return None, *v
