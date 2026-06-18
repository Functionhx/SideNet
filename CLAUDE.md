# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## About

SideNet is a lightweight Transformer-based Left/Right classifier for FSD cone detection. It takes detected cone coordinates as input and outputs per-cone Left/Right labels. It runs as a post-processing stage after the LiDAR detector (e.g., CenterPoint) — the detector's argmax/NMS decoding breaks differentiability, so SideNet trains independently on ground-truth coordinates.

## Architecture

```
Input cones (N, D) where D depends on input_mode
        │
  ┌─────┴─────┐
  │ input_proj │  Linear(D→32) + ReLU       ──→ token feat (32)
  │ pos_enc    │  sin/cos over x,y at 8 freq ──→ pos embed (32)
  └─────┬─────┘
        ▼
  concat → (N, 64) → LayerNorm
        │
        ▼
  TransformerEncoder ×3 (d=64, nhead=4, FFN=128, dropout=0.1)
        │
        ▼
  Linear(64→2) → Left/Right logits
```

Self-attention operates across cones within the same frame — cones "look at" their spatial neighbors to infer side using relative position.

## Training

```bash
cd /home/as/vllm/pc_yolo/SideNet
conda activate openpcdet
python train_sidenet.py --epochs 200 --lr 0.001
```

### Data format

Labels from the bitfsd-generator pipeline (see `bitfsd-generator/src/server.py`). Each frame is `cloud_{id}.txt`, one cone per line:

```
x y z dx dy dz heading class_name Left|Right
```

The `dx dy dz heading` fields are ignored by the loader — only `x y z` and the side label matter.

### Train/val split

Hardcoded in `train_sidenet.py`: frames 0-24 as train, 25-29 as val. Loaded from `bitfsd-annotator/data/center0/label/`.

### Data augmentation

Per-frame Z-rotation (±15°), scale jitter (±3%), and coordinate noise (σ=0.02). These transforms preserve Left/Right labels — no flips, since flipping X/Y would swap Left↔Right.

## Model variants

`sidenet.py` supports three input modes via `input_mode`:
- `xy` (2 dims) — x, y only
- `xyz` (3 dims) — x, y, z
- `xyzs` (4 dims) — x, y, z, score (default for training)

## Key constraint

SideNet is **two-stage only**. It cannot be jointly trained end-to-end with a detector because the detector's output path (argmax → NMS) is non-differentiable. See `docs/backprop_and_differentiability.md` for the full explanation.
