"""Gradio UI for the BraTS 3D U-Net demo (replaces the old Streamlit app.py).

What stays the same: model.py, preprocess.py, inference.py, postprocess.py are used unchanged.
What changed: only the user interface (Streamlit -> Gradio) and one ZeroGPU decorator around the GPU step.
"""
import glob
import os
import tempfile
import time

import matplotlib
matplotlib.use("Agg")                      # headless backend: draw figures without a display
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import gradio as gr
from matplotlib.colors import ListedColormap

# --- your existing modules (unchanged) ---------------------------------------------------------
from inference import segment
from model import load_model
from postprocess import region_volumes_ml, regions_to_labelmap, remove_small_components
from preprocess import load_case, preprocess

# --- ZeroGPU support ---------------------------------------------------------------------------
# On a ZeroGPU Space the `spaces` package is pre-installed; a GPU is attached only while a function
# decorated with @spaces.GPU is running. If it is missing (e.g. you run this file on your laptop),
# we fall back to a no-op decorator so the same file works everywhere.
try:
    import spaces
    gpu = spaces.GPU(duration=120)         # allow up to 120 s of GPU time per call
except ImportError:
    def gpu(fn):
        return fn

# --- configuration -----------------------------------------------------------------------------
# MODEL_REPO is a Space *variable* (Settings -> Variables) like "your-username/brats-unet3d".
# It can also be a local folder (e.g. "../export") for testing on your own computer.
MODEL_REPO = os.environ.get("MODEL_REPO", "YOUR-USERNAME/brats-unet3d")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL_CMAP = ListedColormap(["yellow", "dodgerblue", "red"])   # oedema, non-enhancing core, enhancing
PLANES = {"Axial": 2, "Coronal": 1, "Sagittal": 0}              # plane name -> volume axis

# --- load the model ONCE at start-up (Gradio keeps module-level objects alive between requests) ---
try:
    model, cfg = load_model(MODEL_REPO, DEVICE)
    MODEL_ERROR = None
except Exception as e:                      # show the problem in the UI instead of crashing the Space
    model, cfg, MODEL_ERROR = None, {"modalities_order": ["FLAIR", "T1w", "t1gd", "T2w"],
                                     "inference": {"overlap": 0.5, "threshold": 0.5}}, str(e)

MODALITIES = cfg["modalities_order"]
DEFAULT_OVERLAP = cfg["inference"]["overlap"] if DEVICE.type == "cuda" else 0.25
EXAMPLES = {os.path.basename(p): p for p in sorted(
    glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples", "*.nii*")))}


# ================================================================ GPU step
@gpu
def run_gpu(image_np, overlap):
    """Sliding-window inference. Only this function gets the GPU on ZeroGPU.
    We pass a plain numpy array (not a MetaTensor) so it is cheap and safe to send to the GPU worker."""
    return segment(model, image_np, cfg, DEVICE, overlap=overlap)     # -> (3,H,W,D) float16 probabilities


# ================================================================ helpers
def to_nifti_file(array, affine):
    """Save the label map as a .nii.gz in a temp file and return its path (Gradio serves it for download)."""
    img = nib.Nifti1Image(array.astype(np.uint8), affine)
    path = os.path.join(tempfile.mkdtemp(), "segmentation.nii.gz")
    nib.save(img, path)
    return path


def make_binary(state, threshold, clean, min_vox):
    """Probabilities -> boolean (3,H,W,D) mask [TC, WT, ET], with optional small-island removal."""
    binary = state["probs"] > threshold
    if clean:
        binary = remove_small_components(binary, int(min_vox))
    return binary


# ================================================================ callbacks
def on_source_change(source):
    """Show only the input widgets that belong to the chosen input type."""
    return (gr.update(visible=source == "Example case"),
            gr.update(visible=source == "Upload one 4D NIfTI"),
            gr.update(visible=source == "Upload four NIfTI files"))


def run(source, example, one_file, f0, f1, f2, f3, overlap, progress=gr.Progress()):
    """Main button: load -> preprocess -> GPU inference. Returns the state and resets the slice slider."""
    if MODEL_ERROR:
        raise gr.Error(f"Could not load the model from '{MODEL_REPO}': {MODEL_ERROR}")

    # 1) decide which file(s) to read (same three options as the Streamlit app)
    if source == "Example case":
        if not example:
            raise gr.Error("No example selected (is the examples/ folder in the Space?).")
        paths = [EXAMPLES[example]]
    elif source == "Upload one 4D NIfTI":
        if not one_file:
            raise gr.Error("Please upload a 4D NIfTI file.")
        paths = [one_file]
    else:
        if not all([f0, f1, f2, f3]):
            raise gr.Error(f"Please upload all four files ({', '.join(MODALITIES)}).")
        paths = [f0, f1, f2, f3]

    t0 = time.time()
    try:
        # 2) preprocessing runs on CPU (orientation, 1 mm resampling, crop, z-score)
        progress(0.1, desc="Preprocessing (orientation, 1 mm resampling, crop, normalisation)")
        data, affine = load_case(paths)
        image = preprocess(data, affine, cfg)
        # 3) inference runs on the GPU (ZeroGPU) - may wait briefly in the queue
        progress(0.4, desc="Running 3D sliding-window inference")
        probs = run_gpu(np.asarray(image, dtype=np.float32), float(overlap))
    except Exception as e:
        raise gr.Error(f"Segmentation failed: {e}")

    state = {"image": np.asarray(image, dtype=np.float32), "probs": probs,
             "affine": np.asarray(image.affine), "seconds": time.time() - t0}
    # initial slice = the axial slice with the most whole-tumour voxels
    binary = state["probs"] > cfg["inference"]["threshold"]
    wt_per_slice = binary[1].sum(axis=(0, 1))
    z = int(np.argmax(wt_per_slice)) if binary[1].any() else binary.shape[3] // 2
    return state, gr.update(minimum=0, maximum=binary.shape[3] - 1, value=z, interactive=True)


def on_plane_change(state, plane):
    """Plane changed -> slider range and default slice must follow the new axis."""
    if state is None:
        return gr.update()
    axis = PLANES[plane]
    binary = state["probs"] > cfg["inference"]["threshold"]
    n = binary.shape[axis + 1]
    others = tuple(a for a in range(3) if a != axis)
    idx = int(np.argmax(binary[1].sum(axis=others))) if binary[1].any() else n // 2
    return gr.update(minimum=0, maximum=n - 1, value=idx)


def render(state, mod, plane, alpha, idx, threshold, clean, min_vox):
    """Draw the two-panel figure (scan | scan + prediction) and the volume summary text."""
    if state is None:
        return None, ""
    binary = make_binary(state, threshold, clean, min_vox)
    labelmap = regions_to_labelmap(binary)
    vols = region_volumes_ml(binary)

    axis = PLANES[plane]
    vol = state["image"][MODALITIES.index(mod)]
    idx = int(min(idx, vol.shape[axis] - 1))                 # guard against a stale slider value
    bg = np.take(vol, idx, axis=axis).T
    lab = np.take(labelmap, idx, axis=axis).T
    brain = vol[vol != 0]                                     # contrast window from brain voxels only
    vmin, vmax = (np.percentile(brain, 1), np.percentile(brain, 99)) if brain.size else (None, None)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for a in axes:
        a.imshow(bg, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
        a.axis("off")
    axes[0].set_title(f"{mod} (preprocessed)")
    axes[1].imshow(np.ma.masked_where(lab == 0, lab), cmap=LABEL_CMAP, vmin=0.5, vmax=3.5,
                   alpha=alpha, origin="lower", interpolation="nearest")
    axes[1].set_title("Predicted segmentation")
    plt.tight_layout()

    summary = (f"**Tumour core (TC):** {vols['TC']:.1f} mL  |  **Whole tumour (WT):** {vols['WT']:.1f} mL  |  "
               f"**Enhancing (ET):** {vols['ET']:.1f} mL  \n"
               f"Finished in {state['seconds']:.0f} s. Volumes are in the preprocessed 1 mm grid. "
               f"Legend: 🟨 oedema · 🟦 non-enhancing/necrotic core · 🟥 enhancing tumour")
    return fig, summary


def make_download(state, threshold, clean, min_vox):
    """Build the downloadable NIfTI (labels 1/2/3) for the current threshold / clean-up settings."""
    if state is None:
        return None
    binary = make_binary(state, threshold, clean, min_vox)
    return to_nifti_file(regions_to_labelmap(binary), state["affine"])


# ================================================================ UI
metrics_md = "\n".join(
    f"- **{r}**: Dice {m['dice_mean']:.3f} (median {m['dice_median']:.3f}), HD95 median {m['hd95_median_mm']:.1f} mm"
    for r, m in cfg.get("test_metrics", {}).items()) or "not available"

with gr.Blocks(title="BraTS 3D U-Net") as demo:
    gr.Markdown("# 🧠 Brain tumour segmentation with a 3D U-Net")
    gr.Markdown("⚠️ **Research and education only.** Not a medical device; must not be used for clinical "
                "decisions. Do not upload identifiable patient data.")
    if MODEL_ERROR:
        gr.Markdown(f"❌ **Model failed to load from `{MODEL_REPO}`:** {MODEL_ERROR}")

    state = gr.State()                      # per-user session memory (replaces st.session_state)

    # ---------------- 1. input ----------------
    gr.Markdown("### 1. Choose an input")
    source = gr.Radio(["Example case", "Upload one 4D NIfTI", "Upload four NIfTI files"],
                      value="Example case" if EXAMPLES else "Upload one 4D NIfTI", label="Input type")
    with gr.Group(visible=bool(EXAMPLES)) as grp_example:
        example = gr.Dropdown(list(EXAMPLES), value=next(iter(EXAMPLES), None), label="Example")
    with gr.Group(visible=not EXAMPLES) as grp_one:
        one_file = gr.File(label=f"4D NIfTI (H x W x D x 4), channel order: {', '.join(MODALITIES)}",
                           file_types=[".nii", ".gz"], type="filepath")
    with gr.Row(visible=False) as grp_four:
        four = [gr.File(label=name, file_types=[".nii", ".gz"], type="filepath") for name in MODALITIES]
    source.change(on_source_change, source, [grp_example, grp_one, grp_four])

    # ---------------- settings ----------------
    with gr.Accordion("Settings", open=False):
        overlap = gr.Slider(0.10, 0.75, value=float(DEFAULT_OVERLAP), step=0.05,
                            label="Sliding-window overlap (higher = smoother but slower)")
        threshold = gr.Slider(0.10, 0.90, value=float(cfg["inference"]["threshold"]), step=0.05,
                              label="Probability threshold")
        clean = gr.Checkbox(False, label="Remove small isolated components")
        min_vox = gr.Number(50, minimum=1, maximum=5000, precision=0, label="Minimum component size (voxels)")
        with gr.Accordion("Model test metrics (held-out cases)", open=False):
            gr.Markdown(metrics_md)

    # ---------------- 2. run ----------------
    gr.Markdown("### 2. Run")
    btn = gr.Button("Run segmentation", variant="primary")

    # ---------------- 3. results ----------------
    gr.Markdown("### 3. Results")
    summary = gr.Markdown()
    with gr.Row():
        mod = gr.Dropdown(MODALITIES, value=MODALITIES[0], label="Background modality")
        plane = gr.Radio(list(PLANES), value="Axial", label="Plane")
        alpha = gr.Slider(0.0, 1.0, value=0.6, step=0.05, label="Overlay opacity")
    idx = gr.Slider(0, 154, value=77, step=1, label="Slice", interactive=False)
    plot = gr.Plot()
    download = gr.File(label="Download segmentation (NIfTI, labels 1/2/3)", interactive=False)
    gr.Markdown("The mask lives on the preprocessed grid (RAS, 1 mm, foreground-cropped). Its affine is stored in "
                "the file, so it overlays correctly on the original scan in 3D Slicer or ITK-SNAP.")

    # ---------------- wiring (what triggers what) ----------------
    view_in = [state, mod, plane, alpha, idx, threshold, clean, min_vox]
    dl_in = [state, threshold, clean, min_vox]

    # Run button: inference -> draw -> build download file
    btn.click(run, [source, example, one_file, *four, overlap], [state, idx]) \
       .then(render, view_in, [plot, summary]) \
       .then(make_download, dl_in, download)

    # Cheap view controls only redraw the figure
    for c in (mod, alpha):
        c.change(render, view_in, [plot, summary])
    idx.release(render, view_in, [plot, summary])           # .release = fires when the user lets go of the slider
    # Plane change: first fix the slider range, then redraw
    plane.change(on_plane_change, [state, plane], idx).then(render, view_in, [plot, summary])
    # Threshold / clean-up change the mask itself: redraw and rebuild the download file
    for c in (threshold, clean, min_vox):
        c.change(render, view_in, [plot, summary]).then(make_download, dl_in, download)

if __name__ == "__main__":
    demo.queue(max_size=8).launch()