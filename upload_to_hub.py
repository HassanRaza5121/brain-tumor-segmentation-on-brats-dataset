"""Upload the trained model (+ auto-generated model card) and the Streamlit Space to Hugging Face.

Usage:
  huggingface-cli login            # or: export HF_TOKEN=hf_xxx   (token needs *write* access)
  python upload_to_hub.py --export-dir export --model-repo USER/brats-unet3d \
                          --space-repo USER/brats-segmentation-demo --space-dir space [--private]
"""
import argparse
import json
import os
import shutil

import pandas as pd
from huggingface_hub import HfApi, create_repo

ap = argparse.ArgumentParser()
ap.add_argument("--export-dir", required=True, help="Unzipped brats_export.zip from Colab")
ap.add_argument("--model-repo", required=True)
ap.add_argument("--space-repo", default=None)
ap.add_argument("--space-dir", default="space")
ap.add_argument("--private", action="store_true")
args = ap.parse_args()

cfg = json.load(open(os.path.join(args.export_dir, "config.json")))
res = pd.read_csv(os.path.join(args.export_dir, "test_results.csv"))
regions = cfg["regions_order"]
tr = cfg["training"]

rows = "\n".join(
    f"| {r} | {res[f'Dice_{r}'].mean():.3f} ± {res[f'Dice_{r}'].std():.3f} | {res[f'Dice_{r}'].median():.3f} | "
    f"{res[f'HD95_{r}'].median():.1f} |" for r in regions)

card = f"""---
license: cc-by-sa-4.0
library_name: pytorch
tags: [medical-imaging, segmentation, brain-tumor, brats, 3d-unet, monai]
pipeline_tag: image-segmentation
---

# BraTS 3D U-Net (educational baseline)

A compact 3D U-Net (~5.6 M parameters) that segments glioma sub-regions from multi-modal brain MRI.

**Research and education only. Not a medical device. Not validated for clinical use.**

## Task
* Input: 4 co-registered MRI modalities in this order: **{', '.join(cfg['modalities_order'])}**
* Output: 3 sigmoid maps (multi-label): **{', '.join(regions)}**
  (TC = labels 2+3, WT = labels 1+2+3, ET = label 3 in the MSD coding)

## Architecture and preprocessing
* 3D U-Net, depth {cfg['architecture']['depth']}, {cfg['architecture']['base_filters']} base filters, InstanceNorm + LeakyReLU, concatenation skips
* RAS orientation, 1 mm isotropic resampling, foreground crop, z-score on non-zero voxels per channel
* Inference: sliding window, ROI {cfg['inference']['roi_size']}, Gaussian blending, threshold {cfg['inference']['threshold']}

## Training data
Subset of Medical Segmentation Decathlon **Task01_BrainTumour** (BraTS 2016/17):
{tr['n_train']} train / {tr['n_val']} validation / {tr['n_test']} test patients (split per patient).
Best epoch: {tr['best_epoch']} (validation mean Dice {tr['best_val_mean_dice']:.3f}). Loss: Dice + BCE, AdamW, cosine LR, mixed precision.

## Test results ({len(res)} held-out patients)
| Region | Dice mean ± std | Dice median | HD95 median (mm) |
|---|---|---|---|
{rows}

Evaluated in the preprocessed (RAS, 1 mm, cropped) space. With so few test patients these numbers are only indicative.

## Limitations
Small training set and short schedule (well below competition-level models); enhancing tumour is the weakest region;
possible false-positive islands; single dataset/protocol, so generalisation to other scanners or sites is unknown.

## Usage
```python
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
# UNet3D class: see model.py in the demo Space
weights = load_file(hf_hub_download("{args.model_repo}", "model.safetensors"))
```

## Data credit
Simpson et al., *A large annotated medical image dataset for the development and evaluation of segmentation
algorithms*, 2019 (Medical Segmentation Decathlon, CC-BY-SA 4.0); Menze et al. 2015 and Bakas et al. 2017 (BraTS).
"""
open(os.path.join(args.export_dir, "README.md"), "w").write(card)

api = HfApi()
create_repo(args.model_repo, repo_type="model", exist_ok=True, private=args.private)
for fn in ["model.safetensors", "config.json", "README.md", "training_curves.png", "test_results.csv"]:
    p = os.path.join(args.export_dir, fn)
    if os.path.exists(p):
        api.upload_file(path_or_fileobj=p, path_in_repo=fn, repo_id=args.model_repo, repo_type="model")
print("Model repo ready: https://huggingface.co/" + args.model_repo)

if args.space_repo:
    ex_src, ex_dst = os.path.join(args.export_dir, "examples"), os.path.join(args.space_dir, "examples")
    if os.path.isdir(ex_src):
        shutil.copytree(ex_src, ex_dst, dirs_exist_ok=True)
    create_repo(args.space_repo, repo_type="space", space_sdk="streamlit", exist_ok=True, private=args.private)
    api.upload_folder(folder_path=args.space_dir, repo_id=args.space_repo, repo_type="space",
                      ignore_patterns=["__pycache__/*", "*.pyc"])
    try:
        api.add_space_variable(args.space_repo, "MODEL_REPO", args.model_repo)
    except Exception as e:
        print("Could not set the MODEL_REPO variable automatically; set it in Space > Settings:", e)
    print("Space: https://huggingface.co/spaces/" + args.space_repo)
