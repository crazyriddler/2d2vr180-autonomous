"""workers/idol.py against the original Idol code (speridlabs/idol-sdk), and the image encoders that it borrows from TripoSplat's
code against the ones that Idol uses (transformers, diffusers): the same random weights and the same picture → the same numbers.

Needs tensordict and plyfile, and for the encoders transformers >= 4.56 and diffusers >= 0.40, in the Python that runs it."""

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SMALL = dict(model_channels=96, num_heads=4)


@pytest.fixture(scope="module")
def original(upstream):
    if not (upstream / "idol-sdk").is_dir():
        pytest.skip("no clone of idol-sdk")
    for name in ("tensordict", "plyfile"):
        pytest.importorskip(name)
    sys.path.insert(0, str(upstream / "idol-sdk"))
    mine = sys.modules.pop("idol", None)                    # both are called idol
    try:
        import idol
        from idol import camera, gaussian, preprocess, sampler  # noqa: F401
        from idol.models import decoder, dit
        yield {"dit": dit, "decoder": decoder, "camera": camera, "preprocess": preprocess, "sampler": sampler, "gaussian": gaussian}
    finally:
        sys.path.remove(str(upstream / "idol-sdk"))
        for name in [n for n in sys.modules if n == "idol" or n.startswith("idol.")]:
            del sys.modules[name]
        if mine:
            sys.modules["idol"] = mine
    del idol


@pytest.fixture(scope="module")
def mine():
    import importlib.util

    spec = importlib.util.spec_from_file_location("our_idol", ROOT / "workers" / "idol.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def randomise(net, torch):
    """Every number of its checkpoint random, but small enough for them to stay alive through the blocks."""
    with torch.no_grad():
        for p in net.state_dict().values():
            if p.is_floating_point():
                p.copy_(torch.randn(p.shape) * (0.6 / math.sqrt(p.shape[-1]) if p.ndim > 1 else 0.3) + (0 if p.ndim > 1 else 0.5))
    return net.eval()


def pair(theirs, ours, half, torch):
    randomise(theirs, torch)
    if not half:
        theirs.float()
        theirs.dtype = torch.float32
    ours.load_state_dict(theirs.state_dict(), strict=True)
    assert {k: v.dtype for k, v in ours.state_dict().items()} == {k: v.dtype for k, v in theirs.state_dict().items()}
    return theirs, ours.eval()


@pytest.mark.parametrize("half", [False, True])
def test_the_denoiser_and_its_steps(original, mine, half):
    import torch
    from tensordict import TensorDict

    torch.manual_seed(1)
    args = dict(SMALL, q_token_length=20, in_channels=16, cam_channels=5, cond_channels=40, cond2_channels=24, num_blocks=3, num_refiner_blocks=2)
    theirs, ours = pair(original["dit"].LatentSeqMMFlowModel(**args, num_head_channels=24), mine.Denoiser(**args, half=half), half, torch)
    seen = torch.randn(1, 9, 40), torch.randn(1, 9, 24)
    cond = TensorDict({"feature1": seen[0], "feature2": seen[1]}, batch_size=1)
    z, cam = torch.randn(1, 20, 16), torch.randn(1, 1, 5)
    with torch.no_grad():
        a = theirs(TensorDict({"latent": z, "camera": cam}, batch_size=1), torch.tensor([420.0]), cond)
        b = ours(z, cam, torch.tensor([420.0]), *seen)
    near = dict(rtol=3e-2, atol=3e-3) if half else dict(rtol=1e-4, atol=1e-5)
    assert torch.allclose(a["latent"], b[0], **near) and torch.allclose(a["camera"], b[1], **near) and b[0].std() > 0.05
    g = torch.Generator().manual_seed(7)
    noise = TensorDict({"latent": torch.randn(1, 20, 16, generator=g), "camera": torch.randn(1, 1, 5, generator=g)}, batch_size=1)
    a = original["sampler"].sample_flow(theirs, noise, cond=cond, neg_cond=cond.apply(torch.zeros_like), steps=6, verbose=False, batch_cfg=True)
    b = mine.imagine(ours, seen, steps=6, chance=torch.Generator().manual_seed(7))
    near = dict(rtol=8e-2, atol=2e-2) if half else dict(rtol=1e-3, atol=1e-4)
    assert torch.allclose(a["latent"], b[0], **near) and torch.allclose(a["camera"][0, 0], b[1], **near)


@pytest.mark.parametrize("half", [False, True])
def test_the_points_on_the_object(original, mine, half, monkeypatch):
    import torch

    torch.manual_seed(2)
    Theirs = original["decoder"].OctreeProbabilityFixedlenDecoder
    theirs, ours = pair(Theirs(**SMALL, cond_channels=16, num_blocks=3), mine.Octree(**SMALL, cond_channels=16, num_blocks=3, half=half), half, torch)
    with torch.no_grad():
        theirs.out_proj.weight.mul_(6)                                  # some children get nothing, others nearly everything
        ours.out_proj.weight.mul_(6)
    latent, x = torch.randn(1, 30, 16), torch.rand(50, 3)
    with torch.no_grad():
        a, b = theirs(x[None], torch.tensor([8]), latent)[0], ours(x, 8, latent)
    assert torch.allclose(a, b, **(dict(rtol=3e-2, atol=1e-2) if half else dict(rtol=1e-4, atol=1e-5)))
    # the same chance, the same points in the same order
    monkeypatch.setattr(torch, "rand", lambda *size, **k: torch.full(size[0] if isinstance(size[0], (tuple, list, torch.Size)) else size, 0.37))
    monkeypatch.setattr(torch, "rand_like", lambda t, **k: torch.full(t.shape, 0.37))
    share, count = torch.softmax(torch.randn(400, 8) * 2, -1), torch.randint(0, 90, (400,))
    assert torch.equal(original["decoder"].systematic_sample(share, count), mine.split(share, count))
    if not half:
        with torch.no_grad():
            a, b = Theirs.sample(theirs, latent, num_points=700, level=8)[0], ours.scatter(latent, 700)
        assert a.shape == b.shape == (700, 3) and torch.allclose(a, b)
        assert len(torch.unique((b * 256).long(), dim=0)) > 50


@pytest.mark.parametrize("half", [False, True])
def test_the_splats(original, mine, half):
    import torch

    torch.manual_seed(3)
    config = json.loads("""{"num_gaussians": 32, "lr": {"_xyz": 1.0, "_features_dc": 1.0, "_opacity": 1.0, "_scaling": 1.0, "_rotation": 0.1},
                            "perturbe_size": 1.5, "3d_filter_kernel_size": 0.0009, "scaling_bias": 0.004, "opacity_bias": 0.1}""")
    args = dict(SMALL, in_channels=3, cond_channels=16, num_blocks=3)
    theirs, ours = pair(original["decoder"].GaussianFixedlenDecoder(**args, representation_config=config), mine.Splats(**args, half=half), half, torch)
    points, latent = torch.rand(40, 3), torch.randn(1, 30, 16)
    with torch.no_grad():
        a, b = theirs.to_representation(points[None], theirs(points[None], latent))[0], ours(points, latent)
    near = dict(rtol=5e-2, atol=1e-2) if half else dict(rtol=1e-4, atol=1e-5)
    assert torch.allclose(a.xyz, b["means"], **near) and torch.allclose(a.scaling, b["scales"], **near) and len(b["means"]) == 40 * 32
    assert torch.allclose(a.rotation, b["quats"], **near) and torch.allclose(a.opacity[:, 0], b["opacity"], **near)
    assert torch.allclose((a.features_dc[:, 0] * 0.28209479177387814 + 0.5).clamp(0, 1), b["colors"], **near)


def test_the_camera_and_the_picture(original, mine):
    import torch
    from PIL import Image

    for seed in range(5):
        c = torch.randn(5, generator=torch.Generator().manual_seed(seed))
        c[3:] = c[3:].abs() + 0.3
        a, b = original["camera"].decode_camera(c), mine.camera_of(c)
        assert (90 - math.degrees(a["yaw"]) - b["yaw"] + 180) % 360 - 180 == pytest.approx(0, abs=1e-3)
        assert math.degrees(a["pitch"]) == pytest.approx(b["pitch"], abs=1e-3) and a["radius"] == pytest.approx(b["distance"])
        assert a["fov"] == pytest.approx(b["fov"])
    r = np.random.default_rng(0)
    y, x = np.mgrid[:1024, :1200]
    alpha = np.clip(300 - np.hypot(x - 500, (y - 480) * 1.6), 0, 1) * 255
    rgba = np.dstack([r.integers(0, 256, (1024, 1200, 3)), alpha]).astype(np.uint8)
    a = original["preprocess"].preprocess_image(Image.fromarray(rgba), None, 1024, 1.7)
    assert np.array_equal(np.array(a), np.array(mine.framed(rgba)))


def test_the_image_encoders(upstream, mine, tmp_path, monkeypatch):
    """What reads the picture, with TripoSplat's code and files, is what Idol uses: DINOv3 and the autoencoder of FLUX.2."""
    from functools import partial

    import torch
    import triposplat_model

    transformers, diffusers = pytest.importorskip("transformers"), pytest.importorskip("diffusers")
    from safetensors.torch import save_file

    torch.manual_seed(4)
    with gzip.open(ROOT / "tests" / "data" / "checkpoints.json.gz") as f:
        files = json.load(f)                                                            # what those files hold
    dino = transformers.DINOv3ViTModel(transformers.DINOv3ViTConfig(
        hidden_size=96, num_attention_heads=4, num_hidden_layers=32, intermediate_size=384, patch_size=16, num_register_tokens=4,
        use_gated_mlp=True, hidden_act="silu", layerscale_value=1.0, key_bias=False, image_size=64)).eval()
    named = {k.removeprefix("model."): v for k, v in dino.state_dict().items()}         # transformers 5 has one level more
    assert set(named) == set(files["dino_v3_vit_h"]["tensors"])
    randomise(dino, torch)
    vae = diffusers.AutoencoderKLFlux2(sample_size=64).eval()
    assert {k: list(v.shape) for k, v in vae.state_dict().items()} == {k: v[1] for k, v in files["flux2_vae"]["tensors"].items()}
    with torch.no_grad():
        vae.bn.running_mean.normal_(), vae.bn.running_var.uniform_(0.5, 3)
    save_file({k: v.contiguous() for k, v in named.items()}, tmp_path / "dino.safetensors")
    save_file(vae.state_dict(), tmp_path / "vae.safetensors")
    monkeypatch.setattr(triposplat_model, "DinoV3ViT", partial(triposplat_model.DinoV3ViT, hidden_size=96, num_heads=4, intermediate_size=384))
    rope = next(m for m in dino.modules() if "inv_freq" in dict(m.named_buffers(recurse=False)))
    x = torch.rand(1, 3, 64, 64)
    for dtype, near in ((torch.float32, dict(rtol=1e-3, atol=1e-3)), (torch.bfloat16, dict(rtol=0, atol=0.12))):
        ours, encoder = mine.encoders(tmp_path / "dino.safetensors", tmp_path / "vae.safetensors", torch.device("cpu"), dtype)
        # bfloat16 as transformers does it: the positions stay whole
        waves = rope.inv_freq.clone()
        dino.to(dtype)
        rope.inv_freq = waves
        with torch.no_grad():
            a, b = dino(pixel_values=x.to(dtype)).last_hidden_state.float(), ours(pixel_values=x.to(dtype)).float()
            assert a.shape == b.shape and torch.allclose(a, b, **near) and a.std() > 0.1, float((a - b).abs().max())
            got = vae.to(dtype).encode(x.to(dtype) * 2 - 1).latent_dist.mean
            got = got.view(1, 32, 4, 2, 4, 2).permute(0, 1, 3, 5, 2, 4).reshape(1, 128, 4, 4)
            got = (got - vae.bn.running_mean.view(1, -1, 1, 1)) / torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
            assert torch.allclose(got.float().flatten(2).mT, encoder.encode(x.to(dtype) * 2 - 1), **near)
