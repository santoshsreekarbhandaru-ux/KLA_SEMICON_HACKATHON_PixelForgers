#!/usr/bin/env python3
"""
run_inference.py
=================
Standalone evaluation script for "AI-Based Restoration of Degraded Images
for Semiconductor Inspection" (KLASuperResNet).

Loads the trained model checkpoint, runs inference on every image found in
an input directory, and writes the restored (denoised + 2x super-resolved)
outputs to an output directory as PNG files.

USAGE
-----
    python run_inference.py --input_dir /path/to/test_images \
                             --output_dir /path/to/restored_outputs

    # Optional flags
    python run_inference.py --input_dir DIR --output_dir DIR \
        --checkpoint best_kla_model.pt \
        --self_ensemble \
        --sharpen 0.6 \
        --batch_size 8

Accepted input formats: .npy, .png, .jpg, .jpeg, .tif, .tiff
The script requires NO manual edits to run -- all configuration is via CLI
arguments, with sensible defaults matching the training notebook.

Requirements: torch, torchvision, numpy, pillow
    pip install torch torchvision numpy pillow
"""

import os
import sys
import glob
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import save_image


# ============================================================
# 1. MODEL DEFINITION (must exactly match training notebook)
# ============================================================

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, max(1, channels // reduction), kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(1, channels // reduction), channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(self.avg_pool(x))


class ResBlock(nn.Module):
    def __init__(self, channels, use_ca=True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        )
        self.ca = ChannelAttention(channels) if use_ca else nn.Identity()

    def forward(self, x):
        return x + self.ca(self.conv(x))


class SpatialSelfAttention(nn.Module):
    """Lightweight self-attention for the 32x32 bottleneck layer"""
    def __init__(self, in_channels):
        super().__init__()
        self.query = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch, C, H, W = x.size()
        q = self.query(x).view(batch, -1, H * W).permute(0, 2, 1)
        k = self.key(x).view(batch, -1, H * W)
        attn = torch.bmm(q, k)
        attn = F.softmax(attn, dim=-1)

        v = self.value(x).view(batch, -1, H * W)
        out = torch.bmm(v, attn.permute(0, 2, 1))
        out = out.view(batch, C, H, W)
        return self.gamma * out + x


class KLASuperResNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=64, use_ca=True):
        super().__init__()
        self.use_ca = use_ca

        self.stem = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.enc1_res = nn.Sequential(
            ResBlock(base_channels, use_ca=use_ca),
            ResBlock(base_channels, use_ca=use_ca)
        )
        self.enc1_ca = ChannelAttention(base_channels) if use_ca else nn.Identity()
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1)

        self.enc2_res = nn.Sequential(
            ResBlock(base_channels * 2, use_ca=use_ca),
            ResBlock(base_channels * 2, use_ca=use_ca)
        )
        self.enc2_ca = ChannelAttention(base_channels * 2) if use_ca else nn.Identity()
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1)

        self.bottleneck_res = nn.Sequential(
            ResBlock(base_channels * 4, use_ca=use_ca),
            ResBlock(base_channels * 4, use_ca=use_ca),
            ResBlock(base_channels * 4, use_ca=use_ca)
        )
        self.bottleneck_ca = ChannelAttention(base_channels * 4) if use_ca else nn.Identity()
        self.bottleneck_attn = SpatialSelfAttention(base_channels * 4)

        self.up2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec2_fuse = nn.Conv2d(base_channels * 4 + base_channels * 2, base_channels * 2, kernel_size=3, padding=1)
        self.dec2_res = nn.Sequential(
            ResBlock(base_channels * 2, use_ca=use_ca),
            ResBlock(base_channels * 2, use_ca=use_ca)
        )
        self.dec2_ca = ChannelAttention(base_channels * 2) if use_ca else nn.Identity()

        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec1_fuse = nn.Conv2d(base_channels * 2 + base_channels, base_channels, kernel_size=3, padding=1)
        self.dec1_res = nn.Sequential(
            ResBlock(base_channels, use_ca=use_ca),
            ResBlock(base_channels, use_ca=use_ca)
        )
        self.dec1_ca = ChannelAttention(base_channels) if use_ca else nn.Identity()

        self.refinement = nn.Sequential(
            ResBlock(base_channels, use_ca=use_ca),
            ResBlock(base_channels, use_ca=use_ca)
        )

        self.expand_conv = nn.Conv2d(base_channels, base_channels * 4, kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(2)

        self.recon = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)
        nn.init.xavier_uniform_(self.recon.weight, gain=0.1)
        nn.init.constant_(self.recon.bias, 0.0)

    def forward(self, x):
        bicubic_base = F.interpolate(x, scale_factor=2, mode='bicubic', align_corners=False)

        feat = self.stem(x)

        feat1 = self.enc1_ca(self.enc1_res(feat))
        down1 = self.down1(feat1)

        feat2 = self.enc2_ca(self.enc2_res(down1))
        down2 = self.down2(feat2)

        bot = self.bottleneck_ca(self.bottleneck_res(down2))
        bot = self.bottleneck_attn(bot)

        up2 = self.dec2_fuse(torch.cat([self.up2(bot), feat2], dim=1))
        dec2 = self.dec2_ca(self.dec2_res(up2))

        up1 = self.dec1_fuse(torch.cat([self.up1(dec2), feat1], dim=1))
        dec1 = self.dec1_ca(self.dec1_res(up1))

        ref = self.refinement(dec1)
        ps_feat = self.pixel_shuffle(self.expand_conv(ref))
        net_residual = self.recon(ps_feat)

        net_residual = torch.clamp(net_residual, -0.5, 0.5)

        final_output = net_residual + bicubic_base
        final_output = torch.clamp(final_output, 0.0, 1.0)

        return final_output


# ============================================================
# 2. TEST-TIME UTILITIES (self-ensemble + unsharp sharpening)
# ============================================================

def self_ensemble_predict(model, lr_batch):
    """8-transform test-time self-ensembling (flips + 90-degree rotations)."""
    transforms, inverse_transforms = [], []

    for flip in [False, True]:
        for k in range(4):
            def make_fwd(flip=flip, k=k):
                def fwd(x):
                    if flip:
                        x = torch.flip(x, dims=[3])
                    return torch.rot90(x, k, dims=[2, 3])
                return fwd

            def make_inv(flip=flip, k=k):
                def inv(x):
                    x = torch.rot90(x, -k, dims=[2, 3])
                    if flip:
                        x = torch.flip(x, dims=[3])
                    return x
                return inv

            transforms.append(make_fwd())
            inverse_transforms.append(make_inv())

    preds = []
    with torch.no_grad():
        for fwd, inv in zip(transforms, inverse_transforms):
            out = model(fwd(lr_batch))
            preds.append(inv(out))

    return torch.stack(preds, dim=0).mean(dim=0)


def sharpen_output(tensor, alpha=0.4):
    """Unsharp-mask style high-pass sharpening applied post-inference."""
    if alpha <= 0:
        return tensor
    kernel = (
        torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
            device=tensor.device,
        )
        / 16.0
    )
    kernel = kernel.repeat(tensor.size(1), 1, 1, 1)

    blurred = F.conv2d(tensor, kernel, padding=1, groups=tensor.size(1))
    high_freq = tensor - blurred
    sharpened = tensor + (alpha * high_freq)

    min_val, max_val = tensor.min(), tensor.max()
    return torch.clamp(sharpened, min_val, max_val)


# ============================================================
# 3. TEST DATASET (accepts .npy / .png / .jpg / .tif images)
# ============================================================

class InferenceDataset(Dataset):
    """Loads every supported image file from a flat input directory."""

    VALID_EXTS = (".npy", ".png", ".jpg", ".jpeg", ".tif", ".tiff")

    def __init__(self, input_dir):
        self.input_dir = input_dir
        self.file_paths = sorted(
            p for p in glob.glob(os.path.join(input_dir, "*"))
            if p.lower().endswith(self.VALID_EXTS)
        )
        if len(self.file_paths) == 0:
            raise FileNotFoundError(
                f"No supported image files found in '{input_dir}'. "
                f"Supported extensions: {self.VALID_EXTS}"
            )

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        filename = os.path.basename(file_path)

        if file_path.lower().endswith(".npy"):
            img_arr = np.load(file_path).astype(np.float32)
            if img_arr.ndim == 2:
                tensor_img = torch.from_numpy(img_arr).unsqueeze(0)
            elif img_arr.ndim == 3 and img_arr.shape[0] in (1, 3):
                tensor_img = torch.from_numpy(img_arr)
            else:
                # Fallback: treat as [H, W, C] -> [C, H, W]
                tensor_img = torch.from_numpy(img_arr).permute(2, 0, 1)
        else:
            from PIL import Image
            img = Image.open(file_path).convert("L")  # grayscale, matches 1-channel model
            tensor_img = torch.from_numpy(np.array(img)).float().unsqueeze(0)

        # Collapse to single channel if needed (model expects in_channels=1)
        if tensor_img.shape[0] > 1:
            tensor_img = tensor_img.mean(dim=0, keepdim=True)

        # Per-image min-max normalization to [0, 1]
        min_v, max_v = tensor_img.min(), tensor_img.max()
        if max_v > min_v:
            tensor_img = (tensor_img - min_v) / (max_v - min_v + 1e-8)
        else:
            tensor_img = torch.zeros_like(tensor_img)

        return tensor_img, filename


def collate_variable_size(batch):
    """Groups same-shaped tensors; falls back to batch_size=1 collation
    if input images have mixed resolutions (safe default for robustness)."""
    tensors, filenames = zip(*batch)
    shapes = {t.shape for t in tensors}
    if len(shapes) == 1:
        return torch.stack(tensors, dim=0), list(filenames)
    # Mixed shapes in the same directory: return as a list, handled per-item.
    return list(tensors), list(filenames)


# ============================================================
# 4. MAIN INFERENCE PIPELINE
# ============================================================

def load_model(checkpoint_path, device):
    model = KLASuperResNet(in_channels=1, out_channels=1, base_channels=64, use_ca=True).to(device)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found at '{checkpoint_path}'. "
            f"Pass the correct path via --checkpoint."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()
    return model


def run(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"[INFO] Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[INFO] Loading model from checkpoint: {args.checkpoint}")
    model = load_model(args.checkpoint, device)

    print(f"[INFO] Scanning input directory: {args.input_dir}")
    dataset = InferenceDataset(args.input_dir)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_variable_size,
    )

    print(f"[INFO] Found {len(dataset)} images. Running inference...")
    print(f"[INFO] Self-ensemble: {args.self_ensemble} | Sharpen strength: {args.sharpen}")
    print("-" * 60)

    saved_count = 0
    with torch.no_grad():
        for batch in loader:
            lr_batch, filenames = batch

            if isinstance(lr_batch, list):
                # Mixed-resolution directory: process one image at a time.
                items = [(t.unsqueeze(0), name) for t, name in zip(lr_batch, filenames)]
            else:
                items = [(lr_batch, filenames)]

            for lr_tensor, names in items:
                lr_tensor = lr_tensor.to(device)

                if args.self_ensemble:
                    sr_tensor = self_ensemble_predict(model, lr_tensor)
                else:
                    sr_tensor = model(lr_tensor)

                if args.sharpen > 0:
                    sr_tensor = sharpen_output(sr_tensor, alpha=args.sharpen)

                sr_tensor = torch.clamp(sr_tensor, 0.0, 1.0)

                names_list = names if isinstance(names, list) else [names]
                for i, filename in enumerate(names_list):
                    out_name = os.path.splitext(filename)[0] + ".png"
                    save_path = os.path.join(args.output_dir, out_name)
                    save_image(sr_tensor[i], save_path)
                    saved_count += 1

    print("-" * 60)
    print(f"[DONE] Restored {saved_count} images.")
    print(f"[DONE] Outputs written to: {os.path.abspath(args.output_dir)}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run KLASuperResNet restoration inference on a directory of degraded images."
    )
    parser.add_argument(
        "--input_dir", type=str, required=True,
        help="Path to the directory containing degraded test images (.npy/.png/.jpg/.tif)."
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Path to the directory where restored output images will be written."
    )
    parser.add_argument(
        "--checkpoint", type=str, default="best_kla_model.pt",
        help="Path to the trained model checkpoint (default: best_kla_model.pt in the current directory)."
    )
    parser.add_argument(
        "--batch_size", type=int, default=8,
        help="Batch size for inference (default: 8)."
    )
    parser.add_argument(
        "--self_ensemble", action="store_true",
        help="Enable 8-transform test-time self-ensembling for higher quality (slower, ~8x compute)."
    )
    parser.add_argument(
        "--sharpen", type=float, default=0.0,
        help="Unsharp-mask sharpening strength applied after inference, 0.0-1.0 (default: 0.0, disabled)."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        run(args)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
