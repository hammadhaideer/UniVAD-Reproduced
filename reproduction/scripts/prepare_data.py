"""Build ./data as the authors' loaders expect it (image files are links; nothing is copied):
  data/mvtec/<class>/...                    links to MVTec AD, plus meta.json
  data/VisA_pytorch/1cls/<class>/...        official 1-class split (split_csv/1cls.csv), masks binarised to 0/255 PNG, plus meta.json
The authors' data/mvtec_solver.py looks for a folder named 'metal nut', which does not exist in MVTec AD ('metal_nut'); meta.json is
therefore written here, with the same fields and the same order of files.
usage: python reproduction/scripts/prepare_data.py --mvtec <MVTec AD root> --visa <VisA root>"""
import argparse, json, os
import cv2, pandas as pd

MVTEC = "bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split()
VISA = "candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum".split()
ap = argparse.ArgumentParser(); ap.add_argument("--mvtec"); ap.add_argument("--visa"); a = ap.parse_args()


def link(src, dst):
    if not os.path.exists(src):
        raise SystemExit("missing " + src)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(src), dst)


def meta(root, classes):
    info = {"train": {}, "test": {}}
    for c in classes:
        for ph in info:
            info[ph][c] = []
            for sp in sorted(os.listdir(f"{root}/{c}/{ph}")):
                imgs = sorted(os.listdir(f"{root}/{c}/{ph}/{sp}")); bad = sp != "good"
                masks = sorted(os.listdir(f"{root}/{c}/ground_truth/{sp}")) if bad else []
                if bad and [os.path.splitext(i)[0] for i in imgs] != [os.path.splitext(m)[0].replace("_mask", "") for m in masks]:
                    raise SystemExit(f"image/mask mismatch in {c}/{sp}")
                info[ph][c] += [dict(img_path=f"{c}/{ph}/{sp}/{n}", mask_path=f"{c}/ground_truth/{sp}/{masks[i]}" if bad else "",
                                     cls_name=c, specie_name=sp, anomaly=int(bad)) for i, n in enumerate(imgs)]
    json.dump(info, open(f"{root}/meta.json", "w"), indent=1)
    print(root, "test images:", sum(map(len, info["test"].values())))


if a.mvtec:
    for c in MVTEC:
        link(f"{a.mvtec}/{c}", f"data/mvtec/{c}")
    meta("data/mvtec", MVTEC)
if a.visa:
    out = "data/VisA_pytorch/1cls"
    for r in pd.read_csv(f"{a.visa}/split_csv/1cls.csv").itertuples():
        kind = "good" if r.label == "normal" else "bad"; n = os.path.basename(r.image)
        link(f"{a.visa}/{r.image}", f"{out}/{r.object}/{r.split}/{kind}/{n}")
        if r.split == "test" and kind == "bad":
            os.makedirs(f"{out}/{r.object}/ground_truth/bad", exist_ok=True)
            m = cv2.imread(f"{a.visa}/{r.mask}", cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(f"{out}/{r.object}/ground_truth/bad/{os.path.splitext(n)[0]}.png", (m > 0).astype("uint8") * 255)
    meta(out, VISA)
