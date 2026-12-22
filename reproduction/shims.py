"""Compatibility layer for the authors' unmodified UniVAD code. Import it from the repository root before any of their modules.
None of these touches the method, a threshold or a metric:
  1. GroundingDINO is imported from models/GroundingDINO without installing it. If its compiled operator `_C` is absent, the authors'
     own PyTorch version of deformable attention (multi_scale_deformable_attn_pytorch, same file) is used on the GPU.
  2. All weights are read from pretrained_ckpts/ (see scripts/fetch_checkpoints.sh) instead of the user's cache folders.
"""
import os, sys, warnings

warnings.filterwarnings("ignore")
ROOT = os.getcwd()
CKPT = os.path.join(ROOT, "pretrained_ckpts")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1"); os.environ.setdefault("MPLBACKEND", "Agg")
sys.path[:0] = [ROOT, os.path.join(ROOT, "models", "GroundingDINO")]
import torch

torch.hub.set_dir(os.path.join(CKPT, "torch_hub"))  # checkpoints/dinov2_vitg14_pretrain.pth, checkpoints/dino_deitsmall8_300ep_pretrain.pth


def patch_deformable_attention():
    """Both import names of the module (models.GroundingDINO.groundingdino... and groundingdino...) are covered."""
    n = 0
    for name, mod in list(sys.modules.items()):
        if name.endswith("GroundingDINO.ms_deform_attn") and not hasattr(mod, "_C"):
            def apply(value, shapes, level_start, loc, w, im2col, _f=mod.multi_scale_deformable_attn_pytorch):
                return _f(value, shapes, loc, w)
            mod.MultiScaleDeformableAttnFunction = type("PyTorchFallback", (), {"apply": staticmethod(apply)})
            n += 1
    return n


def patch_clip_cache():
    import models.clip as clip
    orig = clip.create_model_and_transforms
    def create(*a, **k):
        k.setdefault("cache_dir", os.path.join(CKPT, "clip"))
        return orig(*a, **k)
    clip.create_model_and_transforms = create


def seed_all(seed):
    import random, numpy as np
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
