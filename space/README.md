---
title: BraTS 3D U-Net Brain Tumor Segmentation
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: streamlit
app_file: app.py
pinned: false
license: cc-by-sa-4.0
---

# Brain tumour segmentation demo (3D U-Net)

Upload a 4-modality brain MRI (FLAIR, T1w, T1Gd, T2w) and get automatic segmentation of
**TC** (tumour core), **WT** (whole tumour) and **ET** (enhancing tumour).

* Model: see the linked model repository (set by the `MODEL_REPO` Space variable).
* Trained on a subset of Medical Segmentation Decathlon Task01_BrainTumour (BraTS 2016/17).
* **Research and education only. Not a medical device. Do not upload identifiable patient data.**
