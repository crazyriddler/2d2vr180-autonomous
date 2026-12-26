"""workers/views_net.py against the released 4DAnyone code, with small random networks on the CPU."""

import functools

import pytest

torch = pytest.importorskip("torch")
dit = pytest.importorskip("fdanyone.vendor.diffsynth.models.wan_video_dit")

from imaginary_card import DEV  # noqa: E402
import views_net as V  # noqa: E402

SIZE = dict(MODEL_DIM=48, FFN_DIM=80, FREQUENCY_DIM=16, TEXT_DIM=20, NUM_HEADS=2, NUM_LAYERS=4, LATENT_CHANNELS=6)
FRAMES, ROWS, COLS = 5, 8, 12           # of latents


@pytest.fixture
def small(monkeypatch, tmp_path):
    """A small network of the released kind, saved as the released files are."""
    from safetensors.torch import save_file

    for k, v in SIZE.items():
        monkeypatch.setattr(dit, k, v)
    torch.manual_seed(3)
    net = dit.FourDAnyoneDiT(attention_backend="sdpa").eval().requires_grad_(False)
    net.freqs = dit.precompute_freqs_cis_3d(SIZE["MODEL_DIM"] // SIZE["NUM_HEADS"])
    pose = {"pose_encoder.final_proj.weight": torch.randn(48, 7, 1, 1, 1) * 0.1,
            "pose_encoder.final_proj.bias": torch.randn(48) * 0.1, "pose_encoder.scale": torch.tensor([2.0])}
    adapter = {}
    for name, p in net.state_dict().items():
        key = "diffusion_model." + name
        if name.endswith("weight") and p.ndim == 2:
            stem = key[:-len("weight")]
            adapter[stem + "lora_down.weight"] = (torch.randn(3, p.shape[1]) * 0.05).half()
            adapter[stem + "lora_up.weight"] = (torch.randn(p.shape[0], 3) * 0.05).half()
        elif name.endswith("bias"):
            adapter[key[:-len("bias")] + "diff_b"] = (torch.randn_like(p) * 0.02).half()
        elif "norm" in name:
            adapter[key[:-len(".weight")] + ".diff"] = (torch.randn_like(p) * 0.02).half()
    files = tmp_path / "model.safetensors", tmp_path / "adapter.safetensors"
    save_file({k: v.clone() for k, v in {**net.state_dict(), **pose}.items()}, str(files[0]))
    save_file(adapter, str(files[1]))
    return net, pose, files


def inputs(sources):
    g = torch.Generator().manual_seed(5)
    make = functools.partial(torch.randn, generator=g)
    return dict(latents=make(6, 6, FRAMES, ROWS, COLS), sources=make(sources, 6, FRAMES, ROWS, COLS),
                context=make(1, 9, 20), features=make(6, 7, FRAMES, ROWS // 2, COLS // 2),
                empty=make(7, FRAMES, ROWS // 2, COLS // 2))


def released(net, pose, d, timestep):
    project = lambda f: torch.nn.functional.conv3d(  # noqa: E731
        f, pose["pose_encoder.final_proj.weight"].to(f), pose["pose_encoder.final_proj.bias"].to(f)) * 2.0
    packed = 1 if len(d["sources"]) == 1 else 2
    with torch.inference_mode():
        return net(x=d["latents"], x_src=d["sources"], timestep=torch.full((6,), timestep), context=d["context"],
                   pose_features=project(d["features"]), null_pose_feature=project(d["empty"][None]).repeat(packed, 1, 1, 1, 1))


@pytest.mark.parametrize("sources", [1, 5])
def test_the_same_result_as_the_released_network(small, sources):
    net, pose, files = small
    d = inputs(sources)
    mine = V.Views(files[0], None, DEV, dtype=torch.float32)
    with torch.inference_mode():
        got = mine.predict(d["latents"], d["sources"], d["context"], d["features"], d["empty"], 625.0)
    want = released(net, pose, d, 625.0)
    assert got.shape == want.shape == (6, 6, FRAMES, ROWS, COLS)
    assert (got - want).abs().max() < 2e-5 * want.abs().max()


def test_the_pieces_do_not_change_the_result(small, monkeypatch):
    _, _, files = small
    d = inputs(5)
    run = lambda net: net.predict(d["latents"], d["sources"], d["context"], d["features"], d["empty"], 1000.0)  # noqa: E731
    with torch.inference_mode():
        whole = run(V.Views(files[0], None, DEV, dtype=torch.float32))
        monkeypatch.setattr(V, "TOKENS", 24)
        pieces = run(V.Views(files[0], None, DEV, dtype=torch.float32))
    assert (whole - pieces).abs().max() < 2e-5 * whole.abs().max()


def test_blocks_waiting_in_system_memory(small):
    _, _, files = small
    d, said = inputs(5), []
    run = lambda net: net.predict(d["latents"], d["sources"], d["context"], d["features"], d["empty"], 1000.0)  # noqa: E731
    with torch.inference_mode():
        whole = V.Views(files[0], files[1], DEV, dtype=torch.float32)
        assert not whole.waiting
        want = run(whole)
        whole.work_bytes = lambda: 0
        size = whole.block_size * 4
        other = sum(p.numel() * 4 for p in whole.net.parameters())
        V_work, V.Views.work_bytes = V.Views.work_bytes, lambda self: 0
        try:
            some = V.Views(files[0], files[1], DEV, budget=other + 3 * size, dtype=torch.float32, log=said.append)
        finally:
            V.Views.work_bytes = V_work
        assert sorted(some.waiting) == [2, 3] and "2 of 4 blocks" in said[0]
        assert torch.equal(run(some), want)
        assert some.make_room(1) and sorted(some.waiting) == [1, 2, 3]
        assert torch.equal(run(some), want)
        assert some.make_room() and sorted(some.waiting) == [0, 1, 2, 3] and not some.make_room()
        assert torch.equal(run(some), want)


def test_tensors_are_read_as_the_library_does(tmp_path):
    from safetensors.torch import save_file

    made = {"a": torch.randn(3, 5, dtype=torch.bfloat16), "b": torch.arange(7), "none": torch.empty(0, 4),
            "one": torch.tensor(2.5), "half": torch.randn(2, 2, dtype=torch.float16)}
    save_file(made, str(tmp_path / "t.safetensors"), metadata={"who": "me"})
    f = V.TensorFile(tmp_path / "t.safetensors")
    assert set(f.keys()) == set(made) and f.notes == {"who": "me"} and f.shape("a") == [3, 5]
    for k, x in made.items():
        y = f.get(k)
        assert y.dtype == x.dtype and torch.equal(y, x) and y.shape == x.shape
    (tmp_path / "cut.safetensors").write_bytes((tmp_path / "t.safetensors").read_bytes()[:-3])
    cut = V.TensorFile(tmp_path / "cut.safetensors")
    with pytest.raises(OSError, match="cut short"):
        for k in made:
            cut.get(k)


def test_the_adapter_is_added_as_released(small):
    from fdanyone.model.turbo_lora import fuse_turbo_lora

    net, _, files = small
    fuse_turbo_lora(net, files[1])
    mine = V.Views(files[0], files[1], DEV, dtype=torch.float32)
    state = {**mine.net.state_dict(), **{f"blocks.{i}.{k}": v for i, b in enumerate(mine.blocks) for k, v in b.state_dict().items()}}
    theirs = net.state_dict()
    assert state.keys() == theirs.keys()
    assert all(torch.equal(state[k], theirs[k]) for k in theirs)


def test_out_of_memory_moves_blocks_and_repeats(small, monkeypatch):
    _, _, files = small
    d, said = inputs(1), []
    mine = V.Views(files[0], files[1], DEV, dtype=torch.float32, log=said.append)
    args = d["latents"], d["sources"], d["context"], d["features"], d["empty"], 0
    want = mine.advance(*args)
    real, failures = V.run_block, iter([True, True] + [False] * 100)

    def sometimes(*a):
        if next(failures):
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*a)
    monkeypatch.setattr(V, "run_block", sometimes)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    assert torch.equal(mine.advance(*args), want) and len(mine.waiting) == 4
    assert sum("ran out of memory" in s for s in said) == 2


def test_the_whole_trajectory(small):
    """Two groups of six, four steps, with the released routing and scheduler."""
    from fdanyone.config import RANK64_DELTA4 as profile
    from fdanyone.model.denoise import denoise_group
    from fdanyone.model.loader import Denoiser
    from fdanyone.model.routing import routing_steps
    from fdanyone.vendor.diffsynth.schedulers.flow_match import FlowMatchScheduler
    from fdanyone.views import resolve_view_plan

    assert (V.STEPS, V.SHIFT) == (profile.num_inference_steps, profile.scheduler_shift)
    net, pose, files = small
    plan = resolve_view_plan(views_per_layer=12)
    routes = routing_steps(view_plan=plan, num_steps=4, tcr_stride=profile.tcr_stride,
                           freeze_after_one_cycle=profile.freeze_tcr_after_one_cycle)
    d = inputs(5)
    features = torch.randn(12, 7, FRAMES, ROWS // 2, COLS // 2)
    mine = V.Views(files[0], None, DEV, dtype=torch.float32)
    start = mine.noise(12, 42, frames=4 * FRAMES - 3, height=ROWS * 16, width=COLS * 16)
    assert torch.equal(start, torch.randn(12, 6, FRAMES, ROWS, COLS, generator=torch.Generator().manual_seed(42)))
    ticks = []
    got = mine.denoise(start, d["sources"], d["context"], features, d["empty"], routes, lambda: ticks.append(1))
    assert len(ticks) == 4 * 2 * 4

    scheduler = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    scheduler.set_timesteps(4, denoising_strength=1.0)
    theirs = Denoiser(model=net, scheduler=scheduler, dtype=torch.float32)
    project = lambda f: torch.nn.functional.conv3d(f, pose["pose_encoder.final_proj.weight"], pose["pose_encoder.final_proj.bias"]) * 2.0  # noqa: E731
    x = start.clone()
    with torch.inference_mode():
        for step, groups in enumerate(routes):
            for group in groups:
                i = torch.tensor(group)
                x[i] = denoise_group(theirs, x[i], d["sources"], d["context"], project(features[i]),
                                     project(d["empty"][None]).repeat(2, 1, 1, 1, 1), step)
    assert (got - x).abs().max() < 1e-4 * x.abs().max()


def test_attention_in_slices():
    q, k, v = (torch.randn(2, 3, n, 8) for n in (50, 40, 40))
    want = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert (V.sliced_attention(q, k, v, budget=4 * 40 * 7) - want).abs().max() < 1e-5


def test_released_names_and_shapes(checkpoints, same_weights):
    from fdanyone.vendor.diffsynth.models.wan_video_pose_encoder import PoseEncoder

    with torch.device("meta"):
        net, pose = dit.FourDAnyoneDiT(attention_backend="sdpa"), PoseEncoder(out_dim=3072)
    tensors = checkpoints["4danyone"]["tensors"]
    same_weights({**net.state_dict(), **{f"pose_encoder.{k}": v for k, v in pose.state_dict().items()}}, tensors)
    targets = V.adapter_targets(set(tensors), checkpoints["4danyone_turbo_lora"]["tensors"])
    assert sum(len(keys) for keys in targets.values()) == 1099 - sum(".lora_up." in k for k in checkpoints["4danyone_turbo_lora"]["tensors"])
    for name, keys in targets.items():
        for key in keys:
            shape = checkpoints["4danyone_turbo_lora"]["tensors"][key][1]
            if ".lora_down." in key:
                up = checkpoints["4danyone_turbo_lora"]["tensors"][key.replace(".lora_down.", ".lora_up.")][1]
                shape = [up[0], shape[1]]
            assert shape == tensors[name][1], name
    assert checkpoints["4danyone_prompt"]["tensors"]["context"][1] == [1, 512, 4096]


@pytest.mark.ram_only
def test_memory_of_a_step():
    """Eight videos of 121 frames at 1280 x 704: what the card holds besides the weights."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from peak_memory import Peak

    with FakeTensorMode(allow_non_fake_inputs=True):
        with torch.device("meta"):
            net = dit.FourDAnyoneDiT(attention_backend="sdpa").to(torch.bfloat16)
            net.blocks = net.blocks[:2]
            project = torch.nn.Conv3d(256, 3072, 1).to(torch.bfloat16)
        mine = V.Views.__new__(V.Views)
        mine.torch, mine.device, mine.dtype, mine.item, mine.dim = torch, torch.device(DEV), torch.bfloat16, 2, 3072
        mine.net, mine.blocks, mine.waiting = net.to_empty(device="cpu"), net.blocks, {}
        mine.project, mine.project_scale = project.to_empty(device="cpu"), torch.empty(1, dtype=torch.bfloat16)
        mine.freqs = dit.precompute_freqs_cis_3d(128)
        latents, sources = (torch.empty(n, 48, 31, 80, 44, dtype=torch.bfloat16) for n in (6, 5))
        features = [torch.empty(256, 31, 40, 22, dtype=torch.bfloat16)] * 6
        with Peak() as card, torch.inference_mode():
            out = mine.predict(latents, sources, torch.empty(1, 512, 4096, dtype=torch.bfloat16), features, features[0], 1000.0)
        assert tuple(out.shape) == (6, 48, 31, 80, 44)
        assert card.peak < mine.work_bytes() - 0.4 * 2**30, f"{card.peak / 2**30:.2f} GB"


def test_skeleton_features(tmp_path):
    """One video at a time and without the last projection; the released code does six together, empty ones included."""
    from fdanyone.vendor.diffsynth.models.wan_video_pose_encoder import PoseEncoder
    from safetensors.torch import save_file

    torch.manual_seed(1)
    net = PoseEncoder(out_dim=3072).eval().requires_grad_(False)
    torch.nn.init.normal_(net.final_proj.weight, std=0.02)
    save_file({f"pose_encoder.{k}": v for k, v in net.state_dict().items()}, str(tmp_path / "m.safetensors"))
    videos = torch.randint(0, 256, (2, 9, 64, 96, 3), dtype=torch.uint8)
    mine = V.SkeletonEncoder(tmp_path / "m.safetensors", DEV, dtype=torch.float32)
    got = [mine(v) for v in videos] + [mine.empty(9, 64, 96)]
    assert got[0].shape == (256, 3, 2, 3)

    batch = torch.full((3, 3, 9 + net.temporal_prefix, 64, 96), -1.0)
    batch[:2, :, 3:] = videos.permute(0, 4, 1, 2, 3).float() / 127.5 - 1
    batch[:2, :, :3] = batch[:2, :, 3:4]
    with torch.inference_mode():
        want = net(batch)
        ours = torch.stack([net.final_proj(f[None])[0] * net.scale for f in got])
    assert (ours - want).abs().max() < 1e-4 * want.abs().max()


@pytest.fixture
def autoencoder(monkeypatch, tmp_path):
    from fdanyone.vendor.diffsynth.models import wan_video_vae as vae

    real = vae.VideoVAE38_
    monkeypatch.setattr(vae, "VideoVAE38_", lambda z_dim, dim: real(dim=8, dec_dim=16, z_dim=z_dim))
    torch.manual_seed(2)
    theirs = vae.WanVideoVAE38()
    for block in (theirs.model.encoder.middle[1], theirs.model.decoder.middle[1]):
        torch.nn.init.normal_(block.proj.weight, std=0.1)
    torch.save({k.removeprefix("model."): v for k, v in theirs.state_dict().items()}, tmp_path / "vae.pth")
    return theirs, V.Autoencoder(tmp_path / "vae.pth", DEV, dtype=torch.float32)


def test_the_autoencoder(autoencoder):
    theirs, mine = autoencoder
    frames = torch.randint(0, 256, (13, 192, 64, 3), dtype=torch.uint8)
    with torch.inference_mode():
        z = theirs.encode_view(frames.permute(3, 0, 1, 2)[None].float() / 127.5 - 1)[0]
    got = mine.encode(frames)
    assert got.shape == (48, 4, 12, 4) and (got - z).abs().max() < 1e-4 * z.abs().max()

    with torch.inference_mode():
        want = theirs.decode_view(z[None] * 3)[0].add(1).mul(127.5).to(torch.uint8).permute(1, 2, 3, 0)
    out = mine.decode(z * 3)
    assert out.shape == want.shape == (13, 192, 64, 3)
    assert (out.int() - want.int()).abs().max() <= 1 and want.float().std() > 5
    for until in (1, 2, 5, 6, 9):
        assert torch.equal(mine.decode(z * 3, until), out[:until])


def test_the_released_autoencoder_fits_its_network(checkpoints):
    from fdanyone.vendor.diffsynth.models.wan_video_vae import WanVideoVAE38

    file = {k: torch.empty(v[1], device="meta") for k, v in checkpoints["wan22_vae"]["tensors"].items()}
    with torch.device("meta"):
        vae = WanVideoVAE38()
    result = vae.load_state_dict(vae.state_dict_converter().from_civitai(file), strict=True, assign=True)
    assert len(file) == 196 and not result.missing_keys and not result.unexpected_keys


def test_the_autoencoder_in_parts(autoencoder, monkeypatch):
    theirs, mine = autoencoder
    z = torch.randn(48, 2, 40, 4)
    whole = mine.decode(z).float()
    monkeypatch.setattr(mine, "MARGIN", 13)     # everything a pixel can depend on
    mine.parts = 2
    assert (mine.decode(z).float() - whole).abs().max() <= 1
    monkeypatch.undo()
    failures, real = iter([True, False]), mine._decode

    def sometimes(*a):
        if next(failures):
            raise torch.OutOfMemoryError
        return real(*a)
    monkeypatch.setattr(mine, "_decode", sometimes)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    mine.parts = 1
    assert (mine.decode(z).float() - whole).abs().mean() < 1 and mine.parts == 2


@pytest.mark.ram_only
def test_memory_of_the_autoencoder():
    from fdanyone.vendor.diffsynth.models.wan_video_vae import WanVideoVAE38
    from torch._subclasses.fake_tensor import FakeTensorMode

    from peak_memory import Peak

    with FakeTensorMode(allow_non_fake_inputs=True):
        with torch.device("meta"):
            vae = WanVideoVAE38().to(torch.bfloat16)
        vae.to_empty(device="cpu").scale = [torch.empty(48), torch.empty(48)]
        mine = V.Autoencoder.__new__(V.Autoencoder)
        mine.torch, mine.device, mine.dtype, mine.vae, mine.net = torch, torch.device(DEV), torch.bfloat16, vae, vae.model
        held = []
        for parts in (1, 2, 4):
            mine.parts = parts
            with Peak() as card:
                mine.decode(torch.empty(48, 5, 80, 44, dtype=torch.bfloat16))
            held.append(card.peak / 2**30)
        with Peak() as card:
            mine.encode(torch.empty((121, 1280, 704, 3), dtype=torch.uint8))
        held.append(card.peak / 2**30)
    assert held[0] < 9 and held[1] < 6 and held[2] < 5 and held[3] < 5
