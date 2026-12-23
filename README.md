# UniVAD-Reproduced: UniVAD: A Training-free Unified Model for Few-shot Visual Anomaly Detection

**Reproduction** of the paper [UniVAD: A Training-free Unified Model for Few-shot Visual Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2025/html/Gu_UniVAD_A_Training-free_Unified_Model_for_Few-shot_Visual_Anomaly_Detection_CVPR_2025_paper.html) (CVPR 2025). This is **not** the official implementation. It is a fork of the authors' code ([FantasticGNU/UniVAD](https://github.com/FantasticGNU/UniVAD), CC BY-NC-SA 4.0, commit `64d32873dda44fad69786834ea5ee1394ef81975`) plus a reproduction layer, released under the same licence. The authors' code files are unchanged; their README is kept as [README_original.md](README_original.md), and `.gitignore` has extra entries.

## Introduction
UniVAD detects anomalies from a few normal reference images without any training. Grounding DINO and SAM-HQ segment the components of an object (contextual component clustering), patch features of CLIP ViT-L/14@336px and DINOv2 ViT-g/14 are compared with the references inside each component (component-aware patch matching), and a graph-based module compares whole components to find logical anomalies.

In this reproduction the 1-normal-shot setting of the paper's Table 1 is re-run on MVTec AD and VisA. Status: **reproduced on MVTec AD (within 0.3 points) and for VisA pixel AUROC; VisA image AUROC is 0.95 points lower, cause not yet known**. Details: [reproduction/REPRODUCTION.md](reproduction/REPRODUCTION.md).

## Results
1-normal-shot setting, paper Table 1. AUROC in %, one run (seed 0, reference = first training image as in the authors' `test.sh`).

| Dataset | Metric | Shots | Paper | Reproduced | Diff |
|---|---|---|---|---|---|
| MVTec AD | I-AUROC | 1 | 97.8 | 97.56 | -0.24 |
| MVTec AD | P-AUROC | 1 | 96.5 | 96.2 | -0.3 |
| VisA | I-AUROC | 1 | 93.5 | 92.55 | -0.95 |
| VisA | P-AUROC | 1 | 98.2 | 98.0 | -0.2 |

![](figures/results.png)

## Running UniVAD (reproduced)

### Environment Installation
```
git clone --recurse-submodules https://github.com/hammadhaideer/UniVAD-Reproduced.git
cd UniVAD-Reproduced
pip install -r reproduction/requirements.txt
```
`pydensecrf` is compiled from source and needs a C++ compiler. GroundingDINO does not have to be installed: without its compiled operator the authors' own PyTorch version of the same operation is used.

### Prepare pretrained checkpoints
```
bash reproduction/scripts/fetch_checkpoints.sh
```
downloads the public foundation models (Grounding DINO, SAM-HQ ViT-H, CLIP, DINOv2 ViT-g/14, DINO ViT-S/8, BERT; about 9 GB) and checks their SHA-256 ([list](reproduction/provenance/checkpoints.sha256)).

### Prepare data
#### MVTec AD
Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad).
#### VisA
Download [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) with the official `split_csv/1cls.csv`. Then
```
python reproduction/scripts/prepare_data.py --mvtec /path/MVTec-AD --visa /path/VisA
```
builds `data/mvtec` and `data/VisA_pytorch/1cls` as links, with the `meta.json` files.

The medical datasets and MVTec LOCO of the paper are not reproduced here.

### Run the test script
```
GPU=0 bash reproduction/scripts/run_reproduction.sh
```
runs the component segmentation and the authors' `test_univad.py` for both datasets (`SMOKE=1` = one class per dataset). The authors' own `test.sh` is kept unchanged. On a shared GPU, `GPU_MEM_GB=14` sets a hard memory limit for the process.

## Common evaluation interface
`eval_protocol.py` scores any folder of query images with K reference images:
```
python eval_protocol.py --ref_dir <ref folder> --query_dir <query folder> --out_dir <out folder> \
    --category <name> --shots 1 --seed 0 --device cuda:0 --img_size 448
```
- `--shots` must be at least 1 (few-shot method). If `--ref_dir` holds more images, K are drawn with the seed.
- `--category` gives the text prompt of the segmentation. For MVTec AD, VisA and the other classes in `configs/class_histogram/` the authors' config is used; for any other name the prompt is `<name> . ` with the authors' industrial thresholds (0.25 / 0.25).
- Queries are scored independently; labels and masks are never read.

Output listing:
```
out/
├── scores.csv      filename,image_score   (higher = more anomalous)
├── maps/<stem>.npy float16 anomaly map, 448x448, higher = more anomalous
└── run_info.json   method, official repo + commit, checkpoint SHA-256, image size, shots, seed, torch/cuda versions, wall-clock time
```
Pixel maps: **yes**. Tests: `python tests/smoke_test.py --mvtec <MVTec AD root>` (1 category, 2 reference images, 10 queries, finite scores, anomalous > normal on average, same seed twice gives identical scores); the committed log is [logs/smoke_test.log](logs/smoke_test.log).

## Citation:
If you found UniVAD useful, please cite the original paper (this repository only reproduces it):
```
@inproceedings{gu2025univad,
  title={UniVAD: A Training-free Unified Model for Few-shot Visual Anomaly Detection},
  author={Gu, Zhaopeng and Zhu, Bingke and Zhu, Guibo and Chen, Yingying and Tang, Ming and Wang, Jinqiao},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2025}
}
```

## Acknowledgement
All credit for the method and code goes to the authors of UniVAD ([FantasticGNU/UniVAD](https://github.com/FantasticGNU/UniVAD)).
