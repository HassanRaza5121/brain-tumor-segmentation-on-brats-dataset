# Deployment steps

Folder layout (this zip):
```
upload_to_hub.py      # uploads model repo + Space
space/                # Streamlit app (app.py, model.py, preprocess.py, inference.py, postprocess.py, ...)
DEPLOY.md
```

1. Unzip your Colab export (`brats_export.zip`) into a folder called `export/` next to `upload_to_hub.py`.
   It must contain: model.safetensors, config.json, test_results.csv, training_curves.png, examples/.
2. Create a Hugging Face account and a token with **write** access (Settings > Access Tokens).
3. `pip install huggingface_hub pandas`, then `huggingface-cli login` (or `export HF_TOKEN=...`).
4. Run:
   `python upload_to_hub.py --export-dir export --model-repo YOUR_USER/brats-unet3d --space-repo YOUR_USER/brats-segmentation-demo --space-dir space`
5. Open the Space URL it prints. The first build takes a few minutes; the app downloads the weights at start-up.

## Test locally first (recommended)
```
pip install -r space/requirements.txt
cp -r export/examples space/examples
MODEL_REPO=./export streamlit run space/app.py
```
(`MODEL_REPO` can be a local folder containing model.safetensors + config.json.)

## Notes
* Free CPU Spaces are slow for 3D inference (minutes per case); use overlap 0.25 (default on CPU) or a GPU Space.
  For a GPU Space delete the `--extra-index-url` line in `space/requirements.txt`.
* Check the licence in both READMEs (set to cc-by-sa-4.0 because of the MSD data) and change it if you decide otherwise.
* `--private` creates private repos (then add an `HF_TOKEN` secret in the Space settings so it can read the model).
