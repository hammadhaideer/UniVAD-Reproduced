"""Results figure (shared style, see figstyle.py): paper vs reproduced, from tables/summary.csv."""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
import figstyle as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rows = list(csv.DictReader(open(os.path.join(ROOT, "tables", "summary.csv"), encoding="utf-8")))
per_class = json.load(open(os.path.join(ROOT, "results", "metrics.json")))
NAMES = {"mvtec": "MVTec AD", "visa": "VisA"}


def mine(r):
    """Mean over classes, so that a value such as 92.551 is labelled 92.6 as in the authors' log and not 92.5."""
    if r["metric"] != "I-AUROC":
        return float(r["mine"])
    v = [c["I-AUROC"] for c in per_class[f"{r['dataset']}_{r['shots']}shot"].values()]
    return sum(v) / len(v)


os.makedirs(os.path.join(ROOT, "..", "figures"), exist_ok=True)
F.apply()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for ax, metric, title in zip(axes, ("I-AUROC", "P-AUROC"), ("Image-level AUROC (%)", "Pixel-level AUROC (%)")):
    F.panel(ax, [(f"{NAMES[r['dataset']]}\n{r['shots']}-shot", float(r["paper"]), mine(r), None) for r in rows if r["metric"] == metric], title, 80)
F.finish(fig, axes, "UniVAD", "Protocol: 1-normal-shot, first training image as reference, one run (seed 0). Paper: CVPR 2025 Tab. 1.",
         os.path.join(ROOT, "..", "figures", "results.png"))
print("saved")
