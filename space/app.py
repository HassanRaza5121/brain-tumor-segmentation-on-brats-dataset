import glob
import itertools
import os
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import streamlit as st
import torch
from matplotlib.colors import ListedColormap

from inference import segment
from model import load_model
from postprocess import region_volumes_ml, regions_to_labelmap, remove_small_components
from preprocess import load_case, preprocess

MODEL_REPO = os.environ.get("MODEL_REPO", "YOUR-USERNAME/brats-unet3d")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL_CMAP = ListedColormap(["yellow", "dodgerblue", "red"])
_run_ids = itertools.count(1)

st.set_page_config(page_title="BraTS 3D U-Net", page_icon="🧠", layout="wide")
st.title("🧠 Brain tumour segmentation with a 3D U-Net")
st.warning("**Research and education only.** This is not a medical device and must not be used for clinical "
           "decisions. Do not upload identifiable patient data.")


@st.cache_resource(show_spinner="Loading model weights ...")
def get_model(repo_id):
    return load_model(repo_id, DEVICE)


def save_upload(uploaded):
    suffix = ".nii.gz" if uploaded.name.endswith(".gz") else ".nii"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded.getbuffer())
        return f.name


def to_nifti_bytes(array, affine):
    img = nib.Nifti1Image(array.astype(np.uint8), affine)
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as f:
        path = f.name
    nib.save(img, path)
    with open(path, "rb") as f:
        data = f.read()
    os.remove(path)
    return data


# ------------------------------------------------------------------ sidebar
try:
    model, cfg = get_model(MODEL_REPO)
except Exception as e:
    st.error(f"Could not load the model from `{MODEL_REPO}`: {e}")
    st.stop()

MODALITIES = cfg["modalities_order"]
with st.sidebar:
    st.header("Settings")
    st.caption(f"Model: `{MODEL_REPO}`  |  device: **{DEVICE.type}**")
    default_overlap = cfg["inference"]["overlap"] if DEVICE.type == "cuda" else 0.25
    overlap = st.slider("Sliding-window overlap", 0.10, 0.75, float(default_overlap), 0.05,
                        help="Higher = smoother and more accurate but slower. On CPU keep it low.")
    threshold = st.slider("Probability threshold", 0.10, 0.90, float(cfg["inference"]["threshold"]), 0.05)
    clean = st.checkbox("Remove small isolated components", value=False)
    min_vox = st.number_input("Minimum component size (voxels)", 1, 5000, 50, disabled=not clean)
    with st.expander("Model test metrics (held-out cases)"):
        for r, m in cfg.get("test_metrics", {}).items():
            st.write(f"**{r}**: Dice {m['dice_mean']:.3f} (median {m['dice_median']:.3f}), "
                     f"HD95 median {m['hd95_median_mm']:.1f} mm")

# ------------------------------------------------------------------ input
st.subheader("1. Choose an input")
source = st.radio("Input type", ["Example case", "Upload one 4D NIfTI", "Upload four NIfTI files"], horizontal=True)
paths = None
if source == "Example case":
    examples = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "examples", "*.nii*")))
    if examples:
        choice = st.selectbox("Example", examples, format_func=os.path.basename)
        paths = [choice]
    else:
        st.info("No example files found in `examples/`.")
elif source == "Upload one 4D NIfTI":
    up = st.file_uploader(f"4D NIfTI, shape H x W x D x 4, channel order: {', '.join(MODALITIES)}", type=["nii", "gz"])
    if up:
        paths = [save_upload(up)]
else:
    cols = st.columns(4)
    ups = [c.file_uploader(name, type=["nii", "gz"], key=f"up_{name}") for c, name in zip(cols, MODALITIES)]
    if all(ups):
        paths = [save_upload(u) for u in ups]

st.subheader("2. Run")
if st.button("Run segmentation", type="primary", disabled=paths is None):
    try:
        t0 = time.time()
        with st.spinner("Preprocessing (orientation, 1 mm resampling, crop, normalisation) ..."):
            data, affine = load_case(paths)
            image = preprocess(data, affine, cfg)
        with st.spinner("Running 3D sliding-window inference (this can take a few minutes on CPU) ..."):
            probs = segment(model, image, cfg, DEVICE, overlap=overlap)
        st.session_state["result"] = {
            "id": next(_run_ids), "image": np.asarray(image, dtype=np.float32), "probs": probs,
            "affine": np.asarray(image.affine), "seconds": time.time() - t0,
        }
    except Exception as e:
        st.session_state.pop("result", None)
        st.error(f"Segmentation failed: {e}")

# ------------------------------------------------------------------ results
res = st.session_state.get("result")
if res:
    st.subheader("3. Results")
    binary = res["probs"] > threshold                                  # (3,H,W,D) bool
    if clean:
        binary = remove_small_components(binary, int(min_vox))
    labelmap = regions_to_labelmap(binary)
    vols = region_volumes_ml(binary)
    st.caption(f"Finished in {res['seconds']:.0f} s. Volumes are in the preprocessed 1 mm grid.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Tumour core (TC)", f"{vols['TC']:.1f} mL")
    m2.metric("Whole tumour (WT)", f"{vols['WT']:.1f} mL")
    m3.metric("Enhancing (ET)", f"{vols['ET']:.1f} mL")
    st.markdown("🟨 oedema &nbsp; 🟦 non-enhancing / necrotic core &nbsp; 🟥 enhancing tumour")

    c1, c2, c3 = st.columns([1, 1, 2])
    mod = c1.selectbox("Background modality", MODALITIES, index=0)
    plane = c2.radio("Plane", ["Axial", "Coronal", "Sagittal"], horizontal=True)
    alpha = c3.slider("Overlay opacity", 0.0, 1.0, 0.6, 0.05)
    axis = {"Axial": 2, "Coronal": 1, "Sagittal": 0}[plane]
    vol = res["image"][MODALITIES.index(mod)]
    n = vol.shape[axis]
    wt = binary[1]
    default = int(np.argmax(wt.sum(axis=tuple(a for a in range(3) if a != axis)))) if wt.any() else n // 2
    idx = st.slider("Slice", 0, n - 1, default, key=f"slice_{plane}_{res['id']}")

    bg = np.take(vol, idx, axis=axis).T
    lab = np.take(labelmap, idx, axis=axis).T
    brain = vol[vol != 0]
    vmin, vmax = (np.percentile(brain, 1), np.percentile(brain, 99)) if brain.size else (None, None)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for a in axes:
        a.imshow(bg, cmap="gray", origin="lower", vmin=vmin, vmax=vmax); a.axis("off")
    axes[0].set_title(f"{mod} (preprocessed)")
    axes[1].imshow(np.ma.masked_where(lab == 0, lab), cmap=LABEL_CMAP, vmin=0.5, vmax=3.5,
                   alpha=alpha, origin="lower", interpolation="nearest")
    axes[1].set_title("Predicted segmentation")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.download_button("Download segmentation (NIfTI, labels 1/2/3)",
                       to_nifti_bytes(labelmap, res["affine"]), file_name="segmentation.nii.gz")
    st.caption("The mask lives on the preprocessed grid (RAS, 1 mm, foreground-cropped). Its affine is stored in "
               "the file, so it overlays correctly on the original scan in viewers such as 3D Slicer or ITK-SNAP.")
