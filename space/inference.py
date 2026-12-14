"""Sliding-window inference."""
import numpy as np
import torch
from monai.inferers import sliding_window_inference


@torch.no_grad()
def segment(model, image, cfg, device, overlap=None, sw_batch_size=2):
    """image: preprocessed (4,H,W,D) tensor -> sigmoid probabilities (3,H,W,D) float16 numpy [TC, WT, ET]."""
    inf = cfg["inference"]
    roi = tuple(inf["roi_size"])
    overlap = inf["overlap"] if overlap is None else overlap
    x = torch.as_tensor(np.asarray(image), dtype=torch.float32).unsqueeze(0).to(device)
    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        logits = sliding_window_inference(x, roi, sw_batch_size, model, overlap=overlap,
                                          mode=inf.get("mode", "gaussian"))
    return torch.sigmoid(logits.float())[0].cpu().numpy().astype(np.float16)
