"""The body of a person in a picture, in 3D: SAM 3D Body (Meta, SAM License), one picture at a time.

From a picture, the box and outline of one person and the lens it was taken with, it gives in metres, in the camera's
frame (OpenCV: x right, y down, z forward): 70 points of the skeleton, hands included, and the 18,439 vertices of the
body's surface.

The released package (sam_3d_body, pinned in config/runtime-manifest.json) does the work. Loading it takes some care:
it imports a training framework only to inherit from it, fetches the code of its image network from GitHub at run time
(here: the pinned dinov3 package) and opens its weights with a call that would also run code hidden in the file
(here: tensors only).
"""

import contextlib
import importlib.util
import os
import sys
import types

# model_config.yaml of facebook/sam-3d-body-dinov3, the part the network is built from
CONFIG = {
    "TRAIN": {"USE_FP16": True, "FP16_TYPE": "bfloat16"},
    "MODEL": {
        "IMAGE_SIZE": [512, 512], "IMAGE_MEAN": [0.485, 0.456, 0.406], "IMAGE_STD": [0.229, 0.224, 0.225],
        "BACKBONE": {"TYPE": "dinov3_vith16plus", "PRETRAINED_WEIGHTS": "", "FROZEN_STAGES": -1, "DROP_PATH_RATE": 0.1},
        "DECODER": {
            "TYPE": "sam", "DIM": 1024, "DEPTH": 6, "HEADS": 8, "MLP_DIM": 1024, "DIM_HEAD": 64,
            "LAYER_SCALE_INIT": 0.0, "DROP_RATE": 0.0, "ATTN_DROP_RATE": 0.0, "DROP_PATH_RATE": 0.0,
            "FFN_TYPE": "origin", "ENABLE_TWOWAY": False, "REPEAT_PE": True, "FROZEN": False,
            "CONDITION_TYPE": "cliff", "USE_INTRIN_CENTER": True, "DO_INTERM_PREDS": True, "DO_INTERM_SUP": True,
            "DO_KEYPOINT_TOKENS": True, "DO_HAND_DETECT_TOKENS": True, "KEYPOINT_TOKEN_UPDATE": "v2",
            "KEYPOINT_TOKEN_UPDATE_COORD_EMB_USE_MLP": True, "DO_KEYPOINT3D_TOKENS": True},
        "PROMPT_ENCODER": {
            "ENABLE": True, "MAX_NUM_CLICKS": 2, "PROMPT_KEYPOINTS": "mhr70", "FROZEN": False,
            "KEYPOINT_SAMPLER": {"TYPE": "v1", "WORST_RATIO": 0.8, "KEYBODY_RATIO": 0.8, "NEGATIVE_RATIO": 0.1,
                                 "DUMMY_RATIO": 0.1, "DISTANCE_THRESH": 0.0001},
            "MASK_EMBED_TYPE": "v2", "MASK_PROMPT": "v1"},
        "PERSON_HEAD": {"POSE_TYPE": "mhr", "CAMERA_ENABLE": True, "CAMERA_TYPE": "perspective",
                        "ZERO_POSE_INIT": True, "ZERO_POSE_INIT_BODY_FACTOR": 1},
        "MHR_HEAD": {"MLP_DEPTH": 2, "MLP_CHANNEL_DIV_FACTOR": 1},
        "CAMERA_HEAD": {"MLP_DEPTH": 2, "MLP_CHANNEL_DIV_FACTOR": 1, "DEFAULT_SCALE_FACTOR_HAND": 10},
        "ENABLE_BODY": True, "ENABLE_HAND": True},
}


def _stand_ins():
    """Small modules in place of the training framework and of a helper for lists of files, if they are missing."""
    import torch

    if "braceexpand" not in sys.modules and importlib.util.find_spec("braceexpand") is None:
        sys.modules["braceexpand"] = types.ModuleType("braceexpand")
        sys.modules["braceexpand"].braceexpand = lambda s: [s]
    if "pytorch_lightning" in sys.modules or importlib.util.find_spec("pytorch_lightning") is not None:
        return

    class LightningModule(torch.nn.Module):
        def save_hyperparameters(self, *args, **kw):
            pass

        @property
        def device(self):
            return next(self.parameters()).device

    top = types.ModuleType("pytorch_lightning")
    top.LightningModule = LightningModule
    for name, things in {
            "callbacks": {"ModelCheckpoint": type("ModelCheckpoint", (), {})},
            "loggers": {k: type(k, (), {}) for k in ("TensorBoardLogger", "WandbLogger")},
            "utilities": {"rank_zero_only": lambda f: f}}.items():
        part = types.ModuleType(f"pytorch_lightning.{name}")
        part.__dict__.update(things)
        setattr(top, name, part)
        sys.modules[part.__name__] = part
    sys.modules[top.__name__] = top


@contextlib.contextmanager
def _backbone_from_here():
    """The package asks torch.hub for DINOv3's code; the pinned copy answers and nothing is downloaded."""
    import torch
    from dinov3.hub import backbones

    asked = torch.hub.load

    def load(repo, name, source=None, pretrained=False, **kw):
        if repo != "facebookresearch/dinov3" or pretrained:
            raise RuntimeError(f"unexpected download asked for by the body model: {repo} {name}")
        return getattr(backbones, name)(pretrained=False, **kw)

    torch.hub.load = load
    try:
        yield
    finally:
        torch.hub.load = asked


def build(rig_path):
    """The network as released, without its weights; rig_path: the body rig (mhr_model.pt)."""
    os.environ["MOMENTUM_ENABLED"] = "0"        # its rig library is optional: the rig file is used
    _stand_ins()
    import warnings

    from yacs.config import CfgNode

    with warnings.catch_warnings(), _backbone_from_here():
        warnings.simplefilter("ignore")
        from sam_3d_body.models.meta_arch import SAM3DBody

        cfg = CfgNode(CONFIG)
        cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = str(rig_path)
        cfg.freeze()
        return SAM3DBody(cfg), cfg


# tensors the checkpoint does not carry: they come from the rig file, or are only used in training
NOT_IN_FILE = ("head_pose.mhr.", "head_pose_hand.mhr.", "head_pose.hand_pose_comps_ori",
               "head_pose_hand.hand_pose_comps_ori", "backbone.encoder.mask_token")


class Body:
    """``body(picture, outline, K)`` -> {"points": (70,3), "surface": (V,3)} in the camera's frame, metres."""

    def __init__(self, checkpoint, rig_path, device):
        import torch

        for p in (checkpoint, rig_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
        net, cfg = build(rig_path)
        result = net.load_state_dict(torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True), strict=False)
        missing = [k for k in result.missing_keys if not k.startswith(NOT_IN_FILE)]
        if missing or result.unexpected_keys:
            raise ValueError(f"the body model's file does not match its code (missing {missing[:3]}, "
                             f"unknown {result.unexpected_keys[:3]})")
        self._ready(net, cfg, torch.device(device))

    def _ready(self, net, cfg, device):
        import torch
        from sam_3d_body import SAM3DBodyEstimator, sam_3d_body_estimator
        from sam_3d_body.models.meta_arch import sam3d_body

        if device.type != "cuda":      # the package names the card literally in a few places
            for module in (sam_3d_body_estimator, sam3d_body):
                if module.recursive_to.__name__ != "to_cpu":
                    def to_cpu(x, target, _move=module.recursive_to):
                        return _move(x, "cpu" if target == "cuda" else target)
                    module.recursive_to = to_cpu
            torch.Tensor.cuda = lambda self, *args, **kw: self
        self.estimator = SAM3DBodyEstimator(net.to(device).eval(), cfg)
        self.faces = self.estimator.faces

    def __call__(self, picture, outline, K, hands=True):
        """picture (H,W,3) uint8; outline (H,W) bool: the person; K (3,3) in pixels, centred. hands=True also looks at
        each hand on its own (three passes instead of one)."""
        import io

        import numpy as np
        import torch
        from matte import bounds

        y0, y1, x0, x1 = bounds(outline)
        with contextlib.redirect_stdout(io.StringIO()):      # it prints several lines per picture
            found = self.estimator.process_one_image(
                picture, bboxes=np.array([[x0, y0, x1, y1]], np.float32), masks=outline[None].astype(np.uint8),
                cam_int=torch.as_tensor(np.asarray(K), dtype=torch.float32)[None],
                inference_type="full" if hands else "body")[0]
        at = np.asarray(found["pred_cam_t"], np.float64).reshape(1, 3)
        return {"points": found["pred_keypoints_3d"].astype(np.float64)[:, :3] + at,
                "surface": found["pred_vertices"].astype(np.float64) + at}
