"""Common evaluation entry point of the *-Reproduced repositories (UniVAD, CVPR 2025).

Runs the frozen official few-shot model on a folder of query images:
  out_dir/scores.csv        filename,image_score       (higher = more anomalous; the authors' pred_score)
  out_dir/maps/<stem>.npy   float16 anomaly map        (higher = more anomalous; img_size x img_size, whole image)
  out_dir/run_info.json     method, official repo + commit, checkpoint SHA-256, image size, shots, seed, versions, wall-clock time

The two steps of the official code are run: component segmentation (Grounding DINO + SAM-HQ) of the reference and query images, then UniVAD.
The segmentation needs a text prompt. For a class with a file in configs/class_histogram/ the authors' config is used; for any other name the
prompt is "<category> . " with the thresholds of the authors' industrial configs (0.25 / 0.25).
Queries are processed one by one; no labels, no masks, no tuning.

example:
  python eval_protocol.py --ref_dir R --query_dir Q --out_dir out --category screw --shots 1 --seed 0 --device cuda:0 --img_size 448
"""
import argparse, csv, hashlib, json, os, random, sys, tempfile, time

ap = argparse.ArgumentParser()
ap.add_argument("--ref_dir", required=True); ap.add_argument("--query_dir", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--category", required=True); ap.add_argument("--shots", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cuda:0"); ap.add_argument("--img_size", type=int, default=448)
a = ap.parse_args()
if a.shots < 1:
    sys.exit("UniVAD is a few-shot method: --shots must be at least 1")
if a.img_size % 56:
    sys.exit("--img_size must be a multiple of 56 (patch sizes 14 and 8)")
if a.device.startswith("cuda:"):  # the authors' code always uses the first visible GPU
    vis = os.environ.get("CUDA_VISIBLE_DEVICES"); i = int(a.device[5:])
    os.environ["CUDA_VISIBLE_DEVICES"] = vis.split(",")[i] if vis else str(i)
t0 = time.time()
root = os.path.dirname(os.path.abspath(__file__))
ref_dir, query_dir, out_dir = map(os.path.abspath, (a.ref_dir, a.query_dir, a.out_dir))
exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
images = lambda d: sorted(f for f in os.listdir(d) if f.lower().endswith(exts))
refs, names = images(ref_dir), images(query_dir)
if len(refs) < a.shots:
    sys.exit(f"--shots {a.shots} but only {len(refs)} images in {ref_dir}")
if len(refs) > a.shots:
    refs = sorted(random.Random(a.seed).sample(refs, a.shots))
if not names:
    sys.exit(f"no images in {query_dir}")
if len({os.path.splitext(n)[0] for n in names}) != len(names):
    sys.exit("two query images share the same file stem; map files would overwrite each other")

# The authors' code reads and writes fixed relative paths (./masks, ./heat_masks), so it runs in a private folder with links to the repository.
work = tempfile.mkdtemp(prefix="univad_"); os.chdir(work)
for d in ("models", "pretrained_ckpts", "configs", "utils", "UniVAD.py", "modules.py", "bert-base-uncased"):
    if os.path.exists(os.path.join(root, d)):
        os.symlink(os.path.join(root, d), d)
sys.path.insert(0, os.path.join(root, "reproduction"))
import shims
import numpy as np, torch, yaml
import torchvision.transforms as T
from PIL import Image


def stage(src, files, split):  # lossless PNG copies under neutral names, in the folder depth the authors' path handling expects
    out = []
    for i, f in enumerate(files):
        p = f"./data/query/x/{split}/good/{i:05d}.png"; os.makedirs(os.path.dirname(p), exist_ok=True)
        Image.open(os.path.join(src, f)).convert("RGB").save(p, compress_level=1); out.append(p)
    return out


ref_p, q_p = stage(ref_dir, refs, "train"), stage(query_dir, names, "test")
cfg_file = f"configs/class_histogram/{a.category}.yaml"
cfg = yaml.safe_load(open(cfg_file))["grounding_config"] if os.path.exists(cfg_file) else {
    "box_threshold": 0.25, "text_threshold": 0.25, "text_prompt": a.category.replace("_", " ") + " . ", "background_prompt": ""}
from models.component_segmentaion import grounding_segmentation
shims.patch_deformable_attention(); shims.seed_all(a.seed)
grounding_segmentation(ref_p + q_p, "./masks/query/x", cfg)
torch.cuda.empty_cache()

shims.patch_clip_cache(); shims.seed_all(a.seed)
from UniVAD import UniVAD
shims.patch_memory()
model = UniVAD(image_size=a.img_size).to("cuda")
tf = T.Compose([T.Resize((a.img_size, a.img_size)), T.ToTensor()])
load = lambda p: Image.open(p).convert("RGB")
model.setup({"few_shot_samples": torch.stack([tf(load(p)) for p in ref_p]).to("cuda"), "dataset_category": a.category, "image_path": ref_p})
os.makedirs(os.path.join(out_dir, "maps"), exist_ok=True)
rows = []
with torch.no_grad():
    for n, p in zip(names, q_p):
        im = load(p)
        r = model(tf(im).unsqueeze(0).to("cuda"), p, torch.from_numpy(np.array(im.resize((448, 448)))).unsqueeze(0))
        rows.append((n, float(r["pred_score"])))
        np.save(os.path.join(out_dir, "maps", os.path.splitext(n)[0] + ".npy"), r["pred_mask"].squeeze().cpu().numpy().astype(np.float16))
with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["filename", "image_score"]); w.writerows(rows)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


ck = ["groundingdino_swint_ogc.pth", "sam_hq_vit_h.pth", "clip/ViT-L-14-336px.pt", "torch_hub/checkpoints/dinov2_vitg14_pretrain.pth",
      "torch_hub/checkpoints/dino_deitsmall8_300ep_pretrain.pth"]
json.dump({"method": "UniVAD (CVPR 2025)", "official_repo": "https://github.com/FantasticGNU/UniVAD", "official_commit": "64d32873dda44fad69786834ea5ee1394ef81975",
           "checkpoints": {os.path.basename(c): sha(os.path.join("pretrained_ckpts", c)) for c in ck}, "category": a.category, "grounding_config": cfg,
           "gate": model.gate.name, "img_size": a.img_size, "shots": a.shots, "references": refs, "seed": a.seed, "n_queries": len(names), "device": a.device,
           "torch": torch.__version__, "cuda": torch.version.cuda, "pixel_maps": True, "wall_clock_seconds": round(time.time() - t0, 1)},
          open(os.path.join(out_dir, "run_info.json"), "w"), indent=1)
print(f"wrote {len(rows)} scores and maps to {out_dir}")
