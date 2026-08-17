# KLASuperResNet — AI-Based Restoration of Degraded Images for Semiconductor Inspection

A U-Net-style residual network with channel attention and a spatial self-attention
bottleneck that jointly denoises and 2x super-resolves single-channel (grayscale)
semiconductor inspection images. The model predicts a residual on top of a bicubic
upsample of the input, so its output is `bicubic(input) + clamp(learned residual)`.

## Repository contents

| File | Description |
|---|---|
| `Training_Script.ipynb` | End-to-end training notebook: data loading, augmentation, model, loss, training loop, EMA checkpointing, and evaluation/visualization cells. |
| `Evaluation_Script.py` | Standalone, dependency-light CLI script that loads a trained checkpoint and runs inference on a folder of degraded images. This is the script reviewers should use to verify results — it does **not** require the notebook. |
| `requirements.txt` | Python dependencies. |
| `Trained_Model_Weights.zip` | The trained model checkpoint (EMA weights), zipped for upload. See setup step 3 below to restore it. |
| `Restored_Test_Outputs.zip` | Reference outputs produced by the authors, for sanity-checking that a fresh run reproduces the same results. |

## 1. Clone and set up the environment

```bash
git clone <your-repo-url>
cd <your-repo-folder>

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Python 3.11 is recommended (matches the training environment). GPU is optional —
the script auto-detects CUDA, then Apple Silicon (MPS), then falls back to CPU.

## 2. Restore the trained checkpoint

`Trained_Model_Weights.zip` contains the saved checkpoint. PyTorch `.pt`/`.pth`
files are themselves ZIP archives, so the most reliable way to restore it is to
extract the folder and re-zip it under the `.pt` extension:

```bash
unzip Trained_Model_Weights.zip -d _weights_tmp
cd _weights_tmp && zip -r ../kla_model_weights.pt kla_model_weights && cd ..
rm -rf _weights_tmp
```

This produces `kla_model_weights.pt` in the repo root, which `Evaluation_Script.py`
loads directly (it's a raw `state_dict`, not wrapped in a dict — the script handles
this automatically).

## 3. Run inference

Put the degraded images you want restored into a folder (e.g. `test_images/`).
Accepted formats: `.npy`, `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`.

```bash
python Evaluation_Script.py \
    --input_dir test_images \
    --output_dir restored_outputs \
    --checkpoint kla_model_weights.pt
```

Restored images are written to `restored_outputs/` as PNGs, named
`<original_filename>.png`.

### Optional flags

```bash
python Evaluation_Script.py \
    --input_dir test_images \
    --output_dir restored_outputs \
    --checkpoint kla_model_weights.pt \
    --self_ensemble \
    --sharpen 0.4 \
    --batch_size 8
```

- `--self_ensemble` — averages predictions over 8 geometric transforms (flips +
  90° rotations) for a small, well-established PSNR boost at ~8x inference cost.
- `--sharpen <0.0-1.0>` — applies unsharp-mask sharpening after inference
  (default `0.0`, disabled).
- `--batch_size` — inference batch size (default `8`).

### Sanity check

Compare a few files in `restored_outputs/` against the corresponding files in
`Restored_Test_Outputs.zip` — they should match closely (exact pixel match isn't
guaranteed if `--self_ensemble`/`--sharpen` differ from what was used to produce
the reference outputs).

## 4. (Optional) Re-train from scratch

`Training_Script.ipynb` reproduces the full training run. It expects paired
training data laid out as:

```
train/
├── NoisyLR/   # degraded low-resolution inputs, .npy arrays
└── GT/        # matching ground-truth targets, .npy arrays, same filenames
```

Open the notebook and run all cells top to bottom. Key training config (in the
"Training Configuration" cell): 60 epochs, AdamW at `lr=2e-4` with 3-epoch linear
warmup and cosine annealing, weight decay `1e-4`, gradient clipping at `1.0`, and
an EMA of the weights (`decay=0.999`) used for validation/checkpointing. The best
EMA checkpoint is saved as `best_kla_model.pt`, and its weights alone are exported
separately as `kla_model_weights.pt` (the file distributed in
`Trained_Model_Weights.zip`).

Training data itself is not included in this repository.

## Model architecture summary

- Stem conv → 2 encoder stages (residual blocks + channel attention, downsampled
  by strided conv) → 3-block bottleneck with channel attention and a lightweight
  spatial self-attention layer → 2 decoder stages (skip-connected, upsampled by
  nearest-neighbor + fusion conv) → refinement block → pixel-shuffle 2x upsample
  → output conv.
- The network predicts a bounded residual (`clamp(-0.5, 0.5)`) added to a bicubic
  2x upsample of the input, then clamps the final output to `[0, 1]`.
- Full definition: see `KLASuperResNet` (and its `ChannelAttention`, `ResBlock`,
  `SpatialSelfAttention` building blocks) in `Evaluation_Script.py`, which is kept
  in sync with the notebook's model definition.
