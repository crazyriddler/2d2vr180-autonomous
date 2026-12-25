"""workers/infinisplat_net.py against the original InfiniSplat code: the same random weights, the same picture and
prompts -> the same depth, sample points and Gaussians."""

import sys
import types
from importlib.machinery import ModuleSpec
from types import SimpleNamespace

import pytest


def _module(name, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def _stub_modules(torch):
    """What the original imports but this comparison does not need (xformers' attention is PyTorch's SDPA)."""
    import torch.nn.functional as F

    def mea(q, k, v, attn_bias=None):
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                              attn_mask=attn_bias).transpose(1, 2)

    sys.modules.setdefault("xformers", _module("xformers"))
    sys.modules["xformers.ops"] = _module("xformers.ops", memory_efficient_attention=mea, unbind=torch.unbind)
    if "jaxtyping" not in sys.modules:
        class _T:
            def __class_getitem__(cls, item):
                return object

        sys.modules["jaxtyping"] = _module("jaxtyping", Float=_T, Int=_T, Bool=_T, Int64=_T)
    for name, attrs in {"sklearn": [], "sklearn.linear_model": ["RANSACRegressor"],
                        "sklearn.preprocessing": ["PolynomialFeatures"],
                        "sklearn.pipeline": ["make_pipeline"]}.items():
        sys.modules.setdefault(name, _module(name, **{a: (lambda *x, **k: None) for a in attrs}))


@pytest.fixture(scope="module")
def pair(upstream):
    torch = pytest.importorskip("torch")
    _stub_modules(torch)
    real = torch.cuda.get_device_capability
    torch.cuda.get_device_capability = lambda *a: (8, 9)
    sys.path.insert(0, str(upstream / "InfiniSplat" / "InfiniSplat_v1"))
    try:
        for name in ("src.model.encoder", "src.model"):           # their __init__ files pull the renderer in
            path = [str(upstream / "InfiniSplat" / "InfiniSplat_v1" / name.replace(".", "/"))]
            sys.modules[name] = _module(name, __path__=path)
        from src.model.encoder.encoder_infinidepth_query import EncoderInfiniDepthQuery
        from src.model.encoder.gaussian.gaussian_decoder import GaussianDecoderCfg
    finally:
        torch.cuda.get_device_capability = real
    torch.manual_seed(0)
    dec = GaussianDecoderCfg(0.001, 0.001, 1.0, 1.0, 0.1, 1.0, 0.0, 4.0, 0.5, 0.01, 0.99, 0.01, 0.99, 1.0, 100.0, 1.0)
    cfg = SimpleNamespace(name="infinisplat_infinidepth", sample_point_num=9000, image_basic_dim=128,
                          image_backbone_type="vitl16", implicit_gs_query_batch_size=80000,
                          implicit_gs_hidden_list=[1024, 256, 64], gaussian_decoder=dec)
    theirs = EncoderInfiniDepthQuery(cfg).eval()
    # random weights that do something: the original leaves a few buffers unset
    with torch.no_grad():
        for n, p in theirs.named_parameters():
            if "gamma" in n:
                p.fill_(0.1)
        theirs.implicit_gs_head.out_layer.layers[-1].weight.mul_(20)
        last = theirs.depth_predictor.model.depth_implicit_head.out_layer.layers[-2]
        last.weight.mul_(4)
        last.bias.fill_(1.0)
        for n, b in theirs.named_buffers():
            if n.endswith("bias_mask"):
                b.fill_(1)
                b[len(b) // 3: 2 * len(b) // 3] = 0

    for k in [k for k in sys.modules if k == "dinov3" or k.startswith("dinov3.")]:
        del sys.modules[k]                                        # ours: the facebookresearch package
    sys.path.insert(0, str(upstream / "facebookresearch_dinov3"))
    import infinisplat_net as net

    ours = net.InfiniSplat().eval()
    state = {"encoder." + k: v for k, v in theirs.state_dict().items()}
    ours.load_state_dict(net.checkpoint_parts(state), strict=True)
    return torch, net, theirs, ours


def _inputs(torch, h=96, w=128):
    g = torch.Generator().manual_seed(1)
    img = torch.nn.functional.interpolate(torch.rand(1, 3, 12, 16, generator=g), (h, w), mode="bicubic").clamp(0, 1)
    img = (img + 0.05 * torch.rand(1, 3, h, w, generator=g)).clamp(0, 1)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    depth = 3 + 2 * yy + torch.sin(5 * xx)
    depth[30:70, 40:80] = 1.6
    return img, depth


def test_depth_samples_and_gaussians_match(pair):
    torch, net, theirs, ours = pair
    h, w = 96, 128
    img, depth = _inputs(torch, h, w)
    xy, d = net.prompts(depth, torch.ones_like(depth, dtype=torch.bool), n=300)
    disp, mask = torch.zeros(1, 1, h, w), torch.zeros(1, 1, h, w)
    j, i = (xy[:, 0] * w - 0.5).round().long(), (xy[:, 1] * h - 0.5).round().long()
    disp[0, 0, i, j], mask[0, 0, i, j] = 1 / d, 1.0
    with torch.no_grad():
        ref_depth = theirs.depth_predictor({"image": img, "prompt_disparity": disp, "prompt_mask": mask})[0, 0]
        feats = ours.depth.encode(img, xy, d)
        got = ours.depth.query(feats, net.pixel_grid(h, w, "cpu"), far=200.0).reshape(h, w)
    assert ref_depth.std() > 0.01                                 # the comparison is not of two constants
    assert torch.allclose(got, ref_depth, rtol=1e-4, atol=1e-4), (got - ref_depth).abs().max()

    # the sample points, on a depth map with an edge
    from src.model.encoder.depth.infinidepth.sampling_utils import make_sparse_surface_samples

    fx, fy, cx, cy = 110.0, 105.0, w / 2, h / 2
    ref = make_sparse_surface_samples(depth, fx, fy, cx, cy, 9000, image_chw=img[0])
    yx, area, kind, _ = net.surface_samples(depth, img[0], fx, fy, cx, cy, 9000)
    assert len(yx) == len(ref.coords_yx_ndc) == 9000
    nv = int((kind == 0).sum())
    assert nv == int((ref.sample_kind == 0).sum())

    def ids(c):
        return set((((c[:, 0] + 1) / 2 * h - 0.5).round() * w + ((c[:, 1] + 1) / 2 * w - 0.5).round()).long().tolist())

    a, b = ids(yx[:nv]), ids(ref.coords_yx_ndc[:nv])
    assert len(a ^ b) <= 0.01 * len(b)                            # ties may be broken differently
    assert torch.allclose(area[nv:].sum(), ref.sample_responsibility_area_metric[nv:].sum(), rtol=1e-3)

    # the Gaussians of the original's own samples
    K = torch.tensor([[fx / w, 0, 0.5], [0, fy / h, 0.5], [0, 0, 1.0]])[None, None]
    ctx = {"image": img[None], "intrinsics": K, "extrinsics": torch.eye(4)[None, None],
           "prompt_disparity": disp[None], "prompt_mask": mask[None]}
    with torch.no_grad():
        g = theirs(ctx)["gaussians"]
        s = make_sparse_surface_samples(ref_depth, fx, fy, cx, cy, 9000, image_chw=img[0])
        f = ours.image.encode(img)
        raw = ours.head.query(f, s.coords_yx_ndc)
        dz = net._grid(ref_depth[None, None], s.coords_yx_ndc)[:, 0]
        rgb = net._grid(img, s.coords_yx_ndc)
        m, cov, col, op = net.compose(raw, s.coords_yx_ndc, dz, rgb, fx, fy, (h, w), s.sample_responsibility_area_metric,
                                      s.sample_kind, near=dz.min() + 1e-6)
    from src.utils.color_space import linearRGB2sRGB

    assert raw.std() > 0.1
    assert torch.allclose(m, g.mean_vectors[0], rtol=1e-3, atol=1e-4)
    size = g.covariances[0].diagonal(dim1=-2, dim2=-1).sum(-1)
    assert ((cov - g.covariances[0]).abs().amax((1, 2)) / size).max() < 1e-2
    assert torch.allclose(col, linearRGB2sRGB(g.colors[0]), atol=1e-4)
    assert torch.allclose(op, g.opacities[0], atol=1e-5)
