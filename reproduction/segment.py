"""Component segmentation (step 1 of UniVAD) with the authors' grounding_segmentation() and their per-class configs.
Same call as their segment_components.py, restricted to the images the evaluation reads: all test images and the K reference images
(their script also segments every unused training image).  Finished images are skipped, so an interrupted run can be resumed.
usage (repository root): python reproduction/segment.py --dataset mvtec|visa [--class_name bottle ...] [--k_shot 1] [--round 0]"""
import argparse, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shims, yaml
from models.component_segmentaion import grounding_segmentation

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["mvtec", "visa"], required=True); ap.add_argument("--class_name", nargs="*")
ap.add_argument("--k_shot", type=int, default=1); ap.add_argument("--round", type=int, default=0)
a = ap.parse_args()
base, ext = {"mvtec": ("mvtec", "png"), "visa": ("VisA_pytorch/1cls", "JPG")}[a.dataset]
print("deformable attention: PyTorch version" if shims.patch_deformable_attention() else "deformable attention: compiled operator", flush=True)
shims.seed_all(0)
for c in a.class_name or sorted(d for d in os.listdir(f"./data/{base}") if os.path.isdir(f"./data/{base}/{d}")):
    ref = sorted(glob.glob(f"./data/{base}/{c}/train/good/*.{ext}"))[a.round:a.round + a.k_shot]
    out = f"./masks/{base}/{c}"
    todo = [p for p in ref + sorted(glob.glob(f"./data/{base}/{c}/test/*/*.{ext}"))
            if not os.path.exists(os.path.join(out, *os.path.splitext(p)[0].split("/")[-3:], "grounding_mask.png"))]
    cfg = yaml.safe_load(open(f"./configs/class_histogram/{c}.yaml"))["grounding_config"]
    print(c, len(todo), "images,", cfg, flush=True)
    if todo:
        os.makedirs(out, exist_ok=True)
        grounding_segmentation(todo, out, cfg)
print("SEGMENTATION_DONE", a.dataset, flush=True)
