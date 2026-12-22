#!/usr/bin/env bash
# Download every weight UniVAD uses into pretrained_ckpts/ and ./bert-base-uncased, and check the SHA-256. Nothing is trained by the authors:
# all of them are public foundation models.   usage (repository root): bash reproduction/scripts/fetch_checkpoints.sh
set -euo pipefail
HF=${HF:-https://huggingface.co}; D=pretrained_ckpts
get(){ mkdir -p "$(dirname "$2")"; [ -s "$2" ] || { curl -L --fail --retry 5 -C - -o "$2.part" "$1"; mv "$2.part" "$2"; }; }
get https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth $D/groundingdino_swint_ogc.pth
get $HF/lkeab/hq-sam/resolve/main/sam_hq_vit_h.pth $D/sam_hq_vit_h.pth
get https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt $D/clip/ViT-L-14-336px.pt
get https://dl.fbaipublicfiles.com/dinov2/dinov2_vitg14/dinov2_vitg14_pretrain.pth $D/torch_hub/checkpoints/dinov2_vitg14_pretrain.pth
get https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_300ep_pretrain/dino_deitsmall8_300ep_pretrain.pth $D/torch_hub/checkpoints/dino_deitsmall8_300ep_pretrain.pth
for f in config.json vocab.txt tokenizer.json tokenizer_config.json model.safetensors; do get $HF/bert-base-uncased/resolve/main/$f bert-base-uncased/$f; done
sha256sum -c reproduction/provenance/checkpoints.sha256
