"""3D U-Net definition (identical to the training notebook) + weight loading from the Hugging Face Hub."""
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


class ConvBlock(nn.Module):
    """2 x (Conv3D 3x3x3 -> InstanceNorm -> LeakyReLU)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet3D(nn.Module):
    def __init__(self, in_channels=4, out_channels=3, base_filters=16, depth=4):
        super().__init__()
        self.depth = depth
        f = [base_filters * 2 ** i for i in range(depth + 1)]
        self.encoders = nn.ModuleList(
            [ConvBlock(in_channels if i == 0 else f[i - 1], f[i]) for i in range(depth)])
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.bottleneck = ConvBlock(f[depth - 1], f[depth])
        self.upconvs = nn.ModuleList(
            [nn.ConvTranspose3d(f[i + 1], f[i], kernel_size=2, stride=2) for i in reversed(range(depth))])
        self.decoders = nn.ModuleList(
            [ConvBlock(2 * f[i], f[i]) for i in reversed(range(depth))])
        self.head = nn.Conv3d(f[0], out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = dec(x)
        return self.head(x)


def _resolve_files(repo_id):
    """Return (config_path, weights_path). `repo_id` may be a Hub repo id or a local folder."""
    if os.path.isdir(repo_id):
        return os.path.join(repo_id, "config.json"), os.path.join(repo_id, "model.safetensors")
    from huggingface_hub import hf_hub_download
    token = os.environ.get("HF_TOKEN")  # only needed for private repos
    return (hf_hub_download(repo_id, "config.json", token=token),
            hf_hub_download(repo_id, "model.safetensors", token=token))


def load_model(repo_id, device):
    cfg_path, w_path = _resolve_files(repo_id)
    with open(cfg_path) as f:
        cfg = json.load(f)
    a = cfg["architecture"]
    model = UNet3D(a["in_channels"], a["out_channels"], a["base_filters"], a["depth"])
    model.load_state_dict(load_file(w_path))
    return model.to(device).eval(), cfg
