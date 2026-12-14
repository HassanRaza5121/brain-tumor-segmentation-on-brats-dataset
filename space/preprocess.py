"""Inference-time preprocessing. Mirrors the deterministic part of the training pipeline exactly:
RAS orientation -> 1 mm resampling -> foreground crop -> z-score on non-zero voxels (per channel)."""
import nibabel as nib
import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import (Compose, CropForegroundd, NormalizeIntensityd,
                              Orientationd, Spacingd)


def load_case(paths):
    """Return (data[4,H,W,D] float32, affine[4,4]).

    * one path  -> a 4D NIfTI (H, W, D, 4) in the training channel order (MSD format)
    * four paths -> separate 3D NIfTIs, already ordered as in config['modalities_order']
    """
    if len(paths) == 1:
        nii = nib.load(paths[0])
        arr = nii.get_fdata(dtype=np.float32)
        if arr.ndim != 4 or arr.shape[-1] != 4:
            raise ValueError(f"Expected a 4D file with 4 modalities in the last axis, got shape {arr.shape}.")
        return np.moveaxis(arr, -1, 0), nii.affine

    vols, affine, shape = [], None, None
    for p in paths:
        nii = nib.load(p)
        arr = nii.get_fdata(dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"{p}: expected a 3D volume, got shape {arr.shape}.")
        if shape is None:
            shape, affine = arr.shape, nii.affine
        elif arr.shape != shape:
            raise ValueError("All four modalities must have the same shape (co-registered, same grid). "
                             f"Got {shape} and {arr.shape}.")
        vols.append(arr)
    return np.stack(vols, axis=0), affine


def preprocess(data, affine, cfg):
    """data: (4,H,W,D) -> MetaTensor (4,h,w,d) in RAS, 1 mm, cropped, normalised (affine tracked)."""
    if not np.isfinite(data).all():
        data = np.nan_to_num(data)
    if (data != 0).sum() == 0:
        raise ValueError("The image is empty (all zeros).")
    p = cfg["preprocessing"]
    img = MetaTensor(torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)),
                     affine=torch.as_tensor(affine, dtype=torch.float64))
    tf = Compose([
        Orientationd(keys="image", axcodes=p["orientation"]),
        Spacingd(keys="image", pixdim=tuple(p["spacing_mm"]), mode="bilinear"),
        CropForegroundd(keys="image", source_key="image", allow_smaller=True),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ])
    return tf({"image": img})["image"]
