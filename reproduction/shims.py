"""Compatibility layer for the authors' unmodified UniVAD code. Import it from the repository root before any of their modules.
None of these touches the method, a threshold or a metric:
  1. GroundingDINO is imported from models/GroundingDINO without installing it. If its compiled operator `_C` is absent, the authors'
     own PyTorch version of deformable attention (multi_scale_deformable_attn_pytorch, same file) is used on the GPU.
  2. All weights are read from pretrained_ckpts/ (see scripts/fetch_checkpoints.sh) instead of the user's cache folders.
  3. F.cosine_similarity on (N,1,C) x (1,M,C) patch features expands to one N x M x C block (8 GB for two reference images). The same function
     is called on slices of N instead and the results are concatenated; tests/test_sliced_cosine.py checks that the values agree
     to float rounding (1e-6).
"""
import os, sys, warnings

warnings.filterwarnings("ignore")
ROOT = os.getcwd()
CKPT = os.path.join(ROOT, "pretrained_ckpts")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1"); os.environ.setdefault("MPLBACKEND", "Agg")
sys.path[:0] = [ROOT, os.path.join(ROOT, "models", "GroundingDINO")]
import torch

if os.environ.get("GPU_MEM_GB") and torch.cuda.is_available():  # optional hard limit for shared GPUs: this process fails instead of taking more
    torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ["GPU_MEM_GB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0)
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


def sliced_cosine_similarity(x1, x2, dim=1, eps=1e-8, rows=64):
    f = torch.nn.functional.cosine_similarity
    if x1.dim() == 3 and x2.dim() == 3 and dim == 2 and x1.shape[1] == 1 and x2.shape[0] == 1 and x1.shape[0] > rows:
        return torch.cat([f(p, x2, dim=dim, eps=eps) for p in x1.split(rows)], dim=0)
    return f(x1, x2, dim=dim, eps=eps)


class _Functional:
    """torch.nn.functional with the sliced cosine similarity; used only as the name F inside the authors' UniVAD.py."""
    cosine_similarity = staticmethod(sliced_cosine_similarity)

    def __getattr__(self, name):
        return getattr(torch.nn.functional, name)


def patch_memory():
    import UniVAD
    UniVAD.F = _Functional()


def seed_all(seed):
    import random, numpy as np
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
