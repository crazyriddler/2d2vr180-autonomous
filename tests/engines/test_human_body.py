"""workers/human_body.py: the released body network with random weights and a toy rig (CPU)."""

import sys

import numpy as np
import pytest
import torch

import human_body
from imaginary_card import DEV

human_body._stand_ins()                 # the app installs the released package without the training framework that it imports
pytest.importorskip("sam_3d_body.metadata")
pytest.importorskip("fdanyone")


class Rig(torch.nn.Module):
    """The interface of the body rig file: a cloud of points and 127 joints, in centimetres, y up."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.points = torch.nn.Parameter(torch.randn(18439, 3, generator=g) * torch.tensor([20.0, 50.0, 10.0]))
        self.joints = torch.nn.Parameter(torch.randn(127, 3, generator=g) * torch.tensor([20.0, 50.0, 10.0]))

    def forward(self, shape, model, expression):
        n = model.shape[0]
        at = 10.0 * model[:, None, :3]
        turn = torch.zeros(n, 127, 5, device=model.device)
        turn[..., 3:] = 1.0
        return (self.points[None] + at + shape.sum() * 0 + expression.sum() * 0,
                torch.cat([self.joints[None].expand(n, -1, -1) + at, turn], 2))


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    path = tmp_path_factory.mktemp("rig") / "mhr_model.pt"
    torch.jit.script(Rig()).save(str(path))
    return path


def test_the_network_has_the_released_weights_shapes(rig, checkpoints, same_weights):
    import torch._dynamo  # noqa: F401 - half imported otherwise, from inside the empty context

    with torch.device("meta"):
        net, _ = human_body.build(rig)
    same_weights(net.state_dict(), checkpoints["sam3dbody"]["tensors"], ignore=human_body.NOT_IN_FILE)


def test_the_70_points_are_the_ones_the_view_model_is_steered_with():
    from fdanyone.skeleton.keypoints import KEYPOINT_NAMES
    from sam_3d_body.metadata.mhr70 import mhr_names

    def plain(name):
        return name.replace("_", "-").replace("forefinger", "index").replace("ring-finger", "ring").replace(
            "middle-finger", "middle").replace("pinky-finger", "pinky").replace("thumb4", "thumb-tip").replace(
            "thumb3", "thumb-first-joint").replace("thumb2", "thumb-second-joint")

    assert len(mhr_names) == 70
    assert [plain(n) for n in mhr_names] == list(KEYPOINT_NAMES)


@pytest.fixture
def body(rig, monkeypatch):
    """The real network, with 2 of the 32 blocks of its image backbone and random weights."""
    from dinov3.hub import backbones

    build = backbones._make_dinov3_vit
    monkeypatch.setattr(backbones, "_make_dinov3_vit", lambda **kw: build(**{**kw, "depth": 2}))
    monkeypatch.setattr(torch.Tensor, "cuda", torch.Tensor.cuda)
    torch.manual_seed(0)
    net, cfg = human_body.build(rig)
    for head in (net.head_pose, net.head_pose_hand):      # as in the released file: valid places to read from
        head.keypoint_mapping.data[torch.arange(308), torch.arange(308)] = 1
        head.hand_joint_idxs_left.data = torch.arange(62, 89)
        head.hand_joint_idxs_right.data = torch.arange(89, 116)
        head.local_to_world_wrist.data = torch.eye(3)
    b = human_body.Body.__new__(human_body.Body)
    b._ready(net, cfg, torch.device(DEV))
    return b


def test_a_body_comes_out_in_the_camera_frame(body, capsys):
    h, w = 360, 480
    picture = np.random.default_rng(0).integers(0, 255, (h, w, 3), np.uint8)
    outline = np.zeros((h, w), bool)
    outline[60:300, 180:300] = True
    K = np.array([[500.0, 0, w / 2], [0, 500.0, h / 2], [0, 0, 1]])
    for hands in (False, True):
        out = body(picture, outline, K, hands=hands)
        assert out["points"].shape == (70, 3) and out["surface"].shape == (18439, 3)
        assert np.isfinite(out["points"]).all() and np.isfinite(out["surface"]).all()
        assert out["surface"][:, 2].mean() > 0.5          # in front of the camera
    assert capsys.readouterr().out == ""
    assert body.faces.shape == (36874, 3)


def test_the_training_framework_is_not_needed(monkeypatch):
    real = human_body.importlib.util.find_spec
    monkeypatch.setattr(human_body.importlib.util, "find_spec",
                        lambda name: None if name in ("pytorch_lightning", "braceexpand") else real(name))
    for name in [n for n in sys.modules if n.split(".")[0] in ("pytorch_lightning", "braceexpand")]:
        monkeypatch.delitem(sys.modules, name)
    before = set(sys.modules)
    human_body._stand_ins()
    added = {n for n in set(sys.modules) - before if n.split(".")[0] in ("pytorch_lightning", "braceexpand")}
    try:
        import braceexpand
        import pytorch_lightning as pl
        import pytorch_lightning.loggers as loggers
        from pytorch_lightning.utilities import rank_zero_only

        class Net(pl.LightningModule):
            def __init__(self, cfg):
                super().__init__()
                self.save_hyperparameters(logger=False)
                self.part = torch.nn.Linear(2, 2)

        assert Net(None).device == torch.device("cpu") and pl.callbacks.ModelCheckpoint
        assert loggers.TensorBoardLogger and loggers.WandbLogger
        assert rank_zero_only(len)([1, 2]) == 2 and braceexpand.braceexpand("a") == ["a"]
    finally:
        for n in added:
            del sys.modules[n]


def test_a_missing_file_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="model.ckpt"):
        human_body.Body(tmp_path / "model.ckpt", tmp_path / "mhr_model.pt", DEV)
