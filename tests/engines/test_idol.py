"""workers/idol.py: the networks have the shapes of the published files, and work together (small ones, random numbers, CPU).
tests/upstream compares them with the original code."""

import idol
from imaginary_card import DEV
import numpy as np
import object_worker as W
import pytest
import torch
from safetensors.torch import save_file

SMALL = dict(model_channels=48, num_heads=2, num_blocks=2)


def test_the_networks_are_those_of_the_published_files(checkpoints, same_weights, monkeypatch):
    import torch._dynamo  # noqa: F401 - it cannot be loaded later, under the meta device
    import triposplat_model as eyes

    held = {n: {k: torch.empty(v[1], device="meta") for k, v in checkpoints[n]["tensors"].items()} for n in ("dino_v3_vit_h", "flux2_vae")}
    monkeypatch.setattr(eyes.safetensors.torch, "load_file", lambda path: held[path])
    with torch.device("meta"):
        eyes.DinoV3ViT().load_safetensors("dino_v3_vit_h")          # they refuse a file with other names or shapes
        eyes.Flux2VAEEncoder().load_safetensors("flux2_vae")
        for kind, args, name in ((idol.Denoiser, idol.DENOISER, "idol_denoiser"), (idol.Octree, idol.OCTREE, "idol_octree"),
                                 (idol.Splats, idol.SPLATS, "idol_splats")):
            net = kind(**args)
            same_weights(net.state_dict(), checkpoints[name]["tensors"])
            half = {k for k, v in kind(**args, half=True).state_dict().items() if v.dtype == torch.float16}
            assert half and all("blocks." in k or "refiner." in k for k in half) and not any("norm" in k or "shift" in k for k in half)


def test_points_are_shared_out_evenly():
    torch.manual_seed(0)
    share = torch.softmax(torch.randn(3000, 8) * 3, -1)
    share[5], share[6] = 0, torch.tensor([0, 1.0, 0, 0, 0, 0, 0, 0])
    points = torch.randint(0, 200, (3000,))
    got = idol.split(share, points)
    assert torch.equal(got.sum(1), points) and got.min() >= 0
    fair = torch.where(share.sum(1, keepdim=True) > 0, share, torch.full_like(share, 1 / 8)) * points[:, None]
    assert (got.cumsum(1) - fair.cumsum(1)).abs().max() < 1.001 and got[6, 1] == points[6]
    many = torch.stack([idol.split(share[:50], torch.full((50,), 3)) for _ in range(400)]).float().mean(0)
    assert (many - share[:50].where(share[:50].sum(1, keepdim=True) > 0, torch.tensor(1 / 8)) * 3).abs().max() < 0.12        # and nobody is favoured


@pytest.fixture
def small(tmp_path, monkeypatch):
    """The three networks, small and with random numbers, in files; something else that looks at the picture."""
    torch.manual_seed(1)
    files = {}
    for name, kind, args in (("DENOISER", idol.Denoiser, dict(SMALL, q_token_length=40, in_channels=16, cam_channels=5, cond_channels=12,
                                                              cond2_channels=6, num_refiner_blocks=2)),
                             ("OCTREE", idol.Octree, dict(SMALL, cond_channels=16)), ("SPLATS", idol.Splats, dict(SMALL, in_channels=3, cond_channels=16))):
        monkeypatch.setattr(idol, name, args)
        net = kind(**args)
        with torch.no_grad():
            for v in net.state_dict().values():
                v.copy_(torch.randn(v.shape) * 0.2)
        files[name] = str(tmp_path / f"{name}.safetensors")
        save_file(net.state_dict(), files[name])
    looked = []
    monkeypatch.setattr(idol, "encoders", lambda *a: ("dino", "vae"))
    monkeypatch.setattr(idol, "seen_by", lambda picture, dino, vae, chance: looked.append(picture) or (torch.randn(1, 9, 12, device=DEV), torch.randn(1, 9, 6, device=DEV)))
    return {"denoiser_path": files["DENOISER"], "octree_path": files["OCTREE"], "splats_path": files["SPLATS"], "dino_path": "", "vae_path": ""}, looked


def test_the_closest_of_several_tries_stays(small, monkeypatch, tmp_path):
    req, looked = small
    rgba = np.zeros((90, 60, 4), np.uint8)
    rgba[20:70, 10:50] = (200, 100, 50, 255)
    done, seen = [], []
    monkeypatch.setattr(W, "progress", lambda share, text: done.append((share, text)))
    monkeypatch.setattr(W, "LIGHT", 32_768)

    class Judged:
        def __init__(self, s):
            self.s = s

    def judge(light, camera):
        seen.append((light, camera))
        return [0.5, 0.2, 0.9][len(seen) - 1], Judged(light), "R", "t"

    s, (pose, R, t), notes = W.imagine(dict(req, steps=4, tries=3, splats=70_000), rgba, judge, torch.device(DEV), torch)
    assert notes == {"differences": [0.5, 0.2, 0.9], "kept": 2} and pose.s is seen[1][0] and (R, t) == ("R", "t")
    assert len(pose.s["means"]) == 32_768 and len(s["means"]) == 70_000 // 32 * 32 and set(s) == {"means", "scales", "quats", "opacity", "colors"}
    assert not torch.allclose(seen[0][0]["means"], seen[1][0]["means"]) and set(seen[0][1]) == {"yaw", "pitch", "distance", "fov"}
    assert (s["scales"] >= idol.KERNEL).all() and torch.allclose(s["quats"].norm(dim=1), torch.ones(len(s["quats"])))
    shares = [d[0] for d in done]
    assert shares == sorted(shares) and any("3 of 3: step 4 of 4" in d[1] for d in done)
    # the subject is in the middle of a black square, with room around
    picture = np.array(looked[0])
    ys, xs = np.nonzero(picture.sum(-1) > 60)
    assert picture.shape == (1024, 1024, 3) and abs((ys.min() + ys.max()) / 2 - 512) < 20 and abs((xs.min() + xs.max()) / 2 - 512) < 20
    assert (ys.max() - ys.min()) / 1024 == pytest.approx(1 / idol.ROOM, abs=0.03) and picture[512, 512].tolist() == [200, 100, 50]
    # one try, and no more splats than are drawn: nothing is made twice
    seen.clear()
    s, (pose, *_), notes = W.imagine(dict(req, steps=2, splats=1000), rgba, judge, torch.device(DEV), torch)
    assert s is pose.s and len(s["means"]) == idol.FEWEST and notes["kept"] == 1


def test_half_precision_gives_the_same_object(small):
    req, _ = small
    seen, points = (torch.randn(1, 9, 12, device=DEV), torch.randn(1, 9, 6, device=DEV)), torch.rand(200, 3, device=DEV)
    whole, half = ([idol.network(kind, args, req[path], DEV, h) for kind, args, path in (
        (idol.Denoiser, idol.DENOISER, "denoiser_path"), (idol.Octree, idol.OCTREE, "octree_path"), (idol.Splats, idol.SPLATS, "splats_path"))]
        for h in (False, True))
    a, b = (idol.imagine(nets[0], seen, 5, chance=torch.Generator(DEV).manual_seed(3)) for nets in (whole, half))
    assert torch.allclose(a[0], b[0], atol=0.05, rtol=0.02) and torch.allclose(a[1], b[1], atol=0.05, rtol=0.02) and a[0].std() > 0.3
    assert torch.allclose(whole[1](points, 16, a[0]), half[1](points, 16, a[0]), atol=0.02)
    one, two = (nets[2](points, a[0]) for nets in (whole, half))
    assert all(torch.allclose(one[k], two[k], atol=0.02, rtol=0.05) and two[k].dtype == torch.float32 for k in one)


def test_a_wrong_file_is_refused(small):
    req, _ = small
    with pytest.raises(KeyError, match="its tensors are not those of Octree"):
        idol.network(idol.Octree, idol.OCTREE, req["splats_path"], DEV, False)
