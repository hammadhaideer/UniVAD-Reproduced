# UniVAD (CVPR 2025) - reproduction report

Independent reproduction. Paper: Gu, Zhu, Zhu, Chen, Tang, Wang, *UniVAD: A Training-free Unified Model for Few-shot Visual Anomaly Detection*, CVPR 2025 ([proceedings page](https://openaccess.thecvf.com/content/CVPR2025/html/Gu_UniVAD_A_Training-free_Unified_Model_for_Few-shot_Visual_Anomaly_Detection_CVPR_2025_paper.html)). Official code: [FantasticGNU/UniVAD](https://github.com/FantasticGNU/UniVAD), CC BY-NC-SA 4.0, commit `64d32873dda44fad69786834ea5ee1394ef81975`.

## What was run
The authors' component segmentation and their unmodified `test_univad.py` with the arguments of their `test.sh`: MVTec AD (1725 test images) and VisA (2162 test images), 1 normal reference image, 448x448, `--round 0`. The method has no training. One run with seed 0. Commands in `results/commands.txt`, logs and per-image scores in `results/logs/`, parsed values in `results/metrics.json`, hashes of the foundation models in `provenance/checkpoints.sha256`.

## Results (paper Table 1, 1-normal-shot; AUROC in %)
| Dataset | Metric | Shots | Paper | Reproduced | Diff |
|---|---|---|---|---|---|
| MVTec AD | I-AUROC | 1 | 97.8 | 97.56 | -0.24 |
| MVTec AD | P-AUROC | 1 | 96.5 | 96.2 | -0.3 |
| VisA | I-AUROC | 1 | 93.5 | 92.55 | -0.95 |
| VisA | P-AUROC | 1 | 98.2 | 98.0 | -0.2 |

Pixel AUROC is read from the authors' log, which prints one decimal. Image AUROC is recomputed from the per-image scores and agrees with the log for every class.

- **MVTec AD: reproduced** to within 0.3 points on both metrics.
- **VisA pixel AUROC: reproduced** to within 0.2 points.
- **VisA image AUROC: 0.95 points lower.**

![](../figures/results.png)

## Gaps
All four values are lower than in the paper; only VisA image AUROC differs by more than 0.3 points. The paper gives no per-class values for these datasets, so the difference cannot be assigned to classes. Its own tables are not fully consistent either: Table 1 lists 93.5 for VisA, Table 5 lists 93.4 for the full method.

Known candidates:
- **Random clustering.** The released script sets no seed, but classes with several components use random core-set sampling and k-means (`UniVAD.py`, lines 745-771). This affects 8 of the 12 VisA classes and 2 of the 15 MVTec AD classes.
- **Reference image.** With one shot, the result depends on a single image. `test.sh` uses the first training image; the paper does not say how the reference was chosen.
- **Software versions and the replaced operator** (deviations 2 and 5 below).

None of these is confirmed. Two more VisA runs are planned to measure the first two: one with seed 1 and one with the second training image as the reference. Neither has a result yet: the seed 1 run was stopped before it finished because the shared GPU ran out of free memory, and the other was not started.

## Deviations from the authors' setup (all listed)
1. **Fixed seed.** `run_univad.py` sets seed 0; the released script sets none.
2. **Deformable attention.** Grounding DINO's compiled operator was not built; the authors' own PyTorch version from the same file is used.
3. **Memory.** The cosine similarity of `UniVAD.py` is computed in slices, because one block needs up to 8 GB. `tests/test_sliced_cosine.py` compares both versions: the largest difference is 1.9e-9 ([log](../logs/test_sliced_cosine.log)).
4. **Segmentation of used images only.** The authors' script also segments every unused training image; `segment.py` runs the same function on the test images and the reference image.
5. **Environment.** torch 2.5.1 and the versions in `provenance/pip_freeze.txt`, not the authors' versions. `pydensecrf` is built from its public source.
6. **VisA path.** `test.sh` passes `./data/VisA_pytorch`, while the images are read from `./data/VisA_pytorch/1cls`; the second path is passed here.
7. **Not reproduced:** MVTec LOCO, the medical datasets, the few-abnormal-shot setting and the ablations.

Nothing was tuned, and no test label was used to choose a setting.

## What I learned
- UniVAD routes each class by the segmentation of its reference image (`UniVAD.py`, lines 662-673). In these runs MVTec AD has 6 texture, 7 single-object and 2 multi-component classes; VisA has 4 single-object and 8 multi-component classes.
- The multi-component classes are the hard ones: mean image AUROC is 90.14 on the 8 VisA classes and 97.38 on the 4 single-object ones. On MVTec AD the means are 94.29 (multi), 96.50 (single) and 99.88 (texture).
- High pixel AUROC does not imply good image decisions: VisA `macaroni2` has 99.0 at pixel level and 80.67 at image level, MVTec AD `screw` 98.7 and 85.92.

## Limitations I observed
- **One reference image decides the route.** A class is treated as texture, single object or several components from the masks of the first reference image. `zipper` is handled as a texture here.
- **Text prompts per class.** The segmentation uses a hand-written prompt and thresholds for each class (`configs/class_histogram/`), so a new class needs a new prompt. Boxes that are not found cannot be recovered later.
- **Empty segmentation is handled unsafely.** If Grounding DINO finds no box, `component_segmentaion.py` (lines 294-324) still writes `background` and `color_mask`, which then come from the previous image, or do not exist if it is the first one. The full-image mask is created as `(W, H)` instead of `(H, W)`.
- **Different score rules.** For objects the image score is the map maximum plus a global CLIP distance (`UniVAD.py`, line 598); for textures it is the map maximum alone (line 273). Scores are therefore not on one scale across classes.
- **Heavy.** Six foundation models are loaded, and the VisA evaluation alone took 4.9 hours on a shared NVIDIA A40.
- **Only AUROC is reported**, no AP, F1-max or PRO.
