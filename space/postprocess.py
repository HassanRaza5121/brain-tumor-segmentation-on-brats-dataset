"""Pure numpy/scipy helpers (no torch): label maps, volumes, small-component removal."""
import numpy as np
from scipy import ndimage as ndi


def regions_to_labelmap(binary):
    """(3,H,W,D) bool [TC, WT, ET] -> (H,W,D) uint8: 1 = oedema, 2 = non-enhancing/necrotic core, 3 = enhancing."""
    lm = np.zeros(binary.shape[1:], dtype=np.uint8)
    lm[binary[1]] = 1
    lm[binary[0]] = 2
    lm[binary[2]] = 3
    return lm


def region_volumes_ml(binary, voxel_mm3=1.0):
    return {r: float(binary[i].sum()) * voxel_mm3 / 1000.0 for i, r in enumerate(["TC", "WT", "ET"])}


def remove_small_components(binary, min_voxels):
    """Drop connected components smaller than `min_voxels` in every region channel."""
    out = binary.copy()
    for c in range(binary.shape[0]):
        lab, n = ndi.label(binary[c])
        if n == 0:
            continue
        sizes = ndi.sum(binary[c], lab, index=np.arange(1, n + 1))
        keep_ids = 1 + np.nonzero(sizes >= min_voxels)[0]
        out[c] = np.isin(lab, keep_ids)
    return out
