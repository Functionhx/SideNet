#!/usr/bin/env python3
"""
Train SideNet for Left/Right cone classification.

Usage:
    python train_sidenet.py                        # uses ./config.yaml
    python train_sidenet.py config.yaml            # explicit config
    python train_sidenet.py config.yaml --epochs 200 --lr 0.003   # CLI override
"""

import math
import sys
import time
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sidenet import SideNet


# ── YAML config ──────────────────────────────────────────────────────────

def load_config(config_path: str = None, cli_overrides: dict = None) -> dict:
    """Load YAML config, optionally overriding top-level keys from CLI."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent / "config.yaml"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    if cli_overrides:
        for key, value in cli_overrides.items():
            if value is not None:
                section, _, subkey = key.partition(".")
                if subkey and section in cfg:
                    cfg[section][subkey] = value
                elif key in cfg:
                    cfg[key] = value

    return cfg


# ── Data preprocessing ───────────────────────────────────────────────────

def normalize_frame(pts: torch.Tensor) -> torch.Tensor:
    """Center x,y at frame centroid. Makes the model translation-invariant."""
    pts = pts.clone()
    pts[:, 0] -= pts[:, 0].mean()
    pts[:, 1] -= pts[:, 1].mean()
    return pts


# ── Data augmentation ────────────────────────────────────────────────────

def augment_frame(pts: torch.Tensor, rot_range=0.2618,
                  scale_range=(0.97, 1.03), noise_std=0.02):
    """Rotate around frame center (not world origin), scale, and jitter."""
    pts = pts.clone()
    N, device = pts.shape[0], pts.device

    center = pts[:, :2].mean(dim=0)
    pts[:, 0] -= center[0]
    pts[:, 1] -= center[1]

    angle = (torch.rand(1).item() * 2 - 1) * rot_range
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    x, y = pts[:, 0].clone(), pts[:, 1].clone()
    pts[:, 0] = cos_a * x - sin_a * y
    pts[:, 1] = sin_a * x + cos_a * y

    pts[:, 0] += center[0]
    pts[:, 1] += center[1]

    scale = torch.rand(1).item() * (scale_range[1] - scale_range[0]) + scale_range[0]
    pts[:, 0] = center[0] + (pts[:, 0] - center[0]) * scale
    pts[:, 1] = center[1] + (pts[:, 1] - center[1]) * scale

    pts[:, :2] += torch.randn(N, 2, device=device) * noise_std
    return pts


def flip_frame(pts: torch.Tensor, lbl: torch.Tensor):
    """Mirror across Y-axis and swap Left <-> Right labels."""
    pts = pts.clone()
    pts[:, 1] = -pts[:, 1]
    lbl = lbl.clone()
    lbl = 1 - lbl
    return pts, lbl


# ── Batching ─────────────────────────────────────────────────────────────

def collate_frames(frame_pts: List[torch.Tensor], frame_lbl: List[torch.Tensor]):
    """Pack variable-length frames into a padded batch."""
    B = len(frame_pts)
    max_N = max(p.shape[0] for p in frame_pts)

    points = torch.zeros(B, max_N, 4, device=frame_pts[0].device)
    labels = torch.full((B, max_N,), -100, dtype=torch.long, device=frame_lbl[0].device)

    for i, (pts, lbl) in enumerate(zip(frame_pts, frame_lbl)):
        n = pts.shape[0]
        points[i, :n] = pts
        labels[i, :n] = lbl

    return points, labels


# ── Training / evaluation ────────────────────────────────────────────────

def train_epoch(model, optimizer, frames_pts, frames_lbl, batch_size, aug_cfg, normalize=False):
    model.train()
    indices = torch.randperm(len(frames_pts))

    total_loss = 0.0
    correct = 0
    total = 0
    n_batches = 0

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]

        batch_pts, batch_lbl = [], []
        for idx in batch_idx:
            pts = frames_pts[idx].cuda()
            lbl = frames_lbl[idx].cuda()
            if normalize:
                pts = normalize_frame(pts)
            if aug_cfg.get("enabled", True):
                pts = augment_frame(
                    pts,
                    rot_range=aug_cfg.get("rot_range", 0.2618),
                    scale_range=tuple(aug_cfg.get("scale_range", [0.97, 1.03])),
                    noise_std=aug_cfg.get("noise_std", 0.02),
                )
                if torch.rand(1).item() < aug_cfg.get("flip_prob", 0.5):
                    pts, lbl = flip_frame(pts, lbl)
            batch_pts.append(pts)
            batch_lbl.append(lbl)

        pts_batch, lbl_batch = collate_frames(batch_pts, batch_lbl)
        logits = model(pts_batch)
        loss = F.cross_entropy(logits.permute(0, 2, 1), lbl_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        pred = logits.argmax(dim=-1)
        valid = lbl_batch != -100
        correct += (pred[valid] == lbl_batch[valid]).sum().item()
        total += valid.sum().item()

    return total_loss / n_batches, correct / total


@torch.no_grad()
def evaluate(model, frames_pts, frames_lbl, batch_size, normalize=False):
    model.eval()
    correct = 0
    total = 0

    for start in range(0, len(frames_pts), batch_size):
        batch_pts = [normalize_frame(p.cuda()) if normalize else p.cuda()
                     for p in frames_pts[start:start + batch_size]]
        batch_lbl = [l.cuda() for l in frames_lbl[start:start + batch_size]]

        pts_batch, lbl_batch = collate_frames(batch_pts, batch_lbl)
        logits = model(pts_batch)
        pred = logits.argmax(dim=-1)
        valid = lbl_batch != -100
        correct += (pred[valid] == lbl_batch[valid]).sum().item()
        total += valid.sum().item()

    return correct / total


# ── Data loading ─────────────────────────────────────────────────────────

def load_frames(data_dir: str, exclude_dirs: List[str]) -> tuple:
    """Load all cloud_*.txt frames, returning (pts_list, lbl_list)."""
    data_dir = Path(data_dir)

    if (data_dir / "cloud_0.txt").exists():
        cloud_files = sorted(data_dir.glob("cloud_*.txt"),
                             key=lambda p: int(p.stem.split("_")[1]))
    else:
        cloud_files = []
        for sub in sorted(data_dir.iterdir()):
            if not sub.is_dir():
                continue
            if any(pat in sub.name for pat in (exclude_dirs or [])):
                continue
            cloud_files.extend(sorted(sub.glob("cloud_*.txt"),
                                      key=lambda p: int(p.stem.split("_")[1])))
        cloud_files.sort(key=lambda p: (p.parent.name, int(p.stem.split("_")[1])))

    all_pts, all_lbl = [], []
    for cf in cloud_files:
        pts_list, lbl_list = [], []
        with open(cf) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                x, y, z = map(float, parts[:3])
                name_tail = parts[-1] if len(parts) > 7 else ""
                if "Left" in name_tail:
                    side = 0
                elif "Right" in name_tail:
                    side = 1
                else:
                    continue
                pts_list.append([x, y, z, 1.0])
                lbl_list.append(side)
        if pts_list:
            all_pts.append(torch.tensor(pts_list, dtype=torch.float32))
            all_lbl.append(torch.tensor(lbl_list, dtype=torch.long))

    return all_pts, all_lbl, len(cloud_files)


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    # Parse minimal CLI for config path + optional overrides
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, nargs="?", default=None,
                        help="Path to YAML config (default: ./config.yaml)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    args = parser.parse_args()

    # Collect CLI overrides
    overrides = {}
    for key in ["epochs", "lr", "batch_size", "save_dir", "data_dir"]:
        val = getattr(args, key, None)
        if val is not None:
            overrides[key] = val

    cfg = load_config(args.config, overrides)
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    aug_cfg = cfg.get("augmentation", {"enabled": True})
    save_cfg = cfg.get("save", {})
    normalize = data_cfg.get("normalize") in ("center", True)

    # ── Print config ──────────────────────────────────────────────────
    print("Configuration:")
    print(f"  data: {data_cfg['data_dir']}")
    print(f"  model: {model_cfg['architecture']}"
          + (f", d={model_cfg['d_model']}, heads={model_cfg['nhead']}, layers={model_cfg['num_layers']}"
             if 'd_model' in model_cfg else ""))
    print(f"  training: epochs={train_cfg['epochs']}, batch={train_cfg['batch_size']}, "
          f"lr={train_cfg['lr']}")
    print()

    # ── Load data ──────────────────────────────────────────────────────
    all_pts, all_lbl, n_files = load_frames(
        data_cfg["data_dir"], data_cfg.get("exclude_dirs", [])
    )
    print(f"Found {n_files} frames in {data_cfg['data_dir']}")

    n = len(all_pts)
    n_val = max(1, int(n * data_cfg["val_ratio"]))
    indices = torch.randperm(n).tolist()
    val_idx, train_idx = indices[:n_val], indices[n_val:]

    train_pts = [all_pts[i] for i in train_idx]
    train_lbl = [all_lbl[i] for i in train_idx]
    val_pts = [all_pts[i] for i in val_idx]
    val_lbl = [all_lbl[i] for i in val_idx]

    print(f"Train: {len(train_pts)} frames, {sum(p.shape[0] for p in train_pts)} cones")
    print(f"Val:   {len(val_pts)} frames, {sum(p.shape[0] for p in val_pts)} cones")

    # ── Model ──────────────────────────────────────────────────────────
    architecture = model_cfg.get("architecture", "transformer")
    if architecture == "dgcnn":
        from sidenet import DGCNN
        model = DGCNN(
            input_dim=SideNet.INPUT_DIMS[data_cfg["input_mode"]],
            k=model_cfg.get("dgcnn_k", 16),
            hidden_dims=model_cfg.get("dgcnn_dims", [64, 64, 128]),
            dropout=model_cfg["dropout"],
        ).cuda()
    elif architecture == "pointnet2":
        from sidenet import PointNet2
        model = PointNet2(
            input_dim=SideNet.INPUT_DIMS[data_cfg["input_mode"]],
            dropout=model_cfg["dropout"],
        ).cuda()
    elif architecture == "pointnet":
        from sidenet import PointNet
        model = PointNet(
            input_dim=SideNet.INPUT_DIMS[data_cfg["input_mode"]],
            dropout=model_cfg["dropout"],
        ).cuda()
    elif architecture == "knn":
        model = None
    else:
        model = SideNet(
            input_mode=data_cfg["input_mode"],
            d_model=model_cfg["d_model"],
            nhead=model_cfg["nhead"],
            num_layers=model_cfg["num_layers"],
            dim_feedforward=model_cfg.get("dim_feedforward", 128),
            dropout=model_cfg["dropout"],
        ).cuda()

    # ── k-NN baseline (no training) ───────────────────────────────────
    if architecture == "knn":
        k = model_cfg.get("knn_k", 5)
        weighted = model_cfg.get("knn_weighted", False)
        print(f"k-NN: k={k}{' weighted' if weighted else ' majority vote'}")

        @torch.no_grad()
        def knn_eval(pts_list, lbl_list, bs):
            correct, total = 0, 0
            for i in range(0, len(pts_list), bs):
                pts_b = [p.cuda() for p in pts_list[i:i+bs]]
                lbl_b = [l.cuda() for l in lbl_list[i:i+bs]]
                pts_pad, lbl_pad = collate_frames(pts_b, lbl_b)
                for j in range(len(pts_b)):
                    p, l = pts_pad[j], lbl_pad[j]
                    valid = l != -100
                    pv, lv = p[valid], l[valid]
                    if len(lv) < 2:
                        continue
                    dist = torch.cdist(pv[:, :2], pv[:, :2])
                    dist.fill_diagonal_(float('inf'))
                    _, knn_idx = dist.topk(min(k, len(lv)), dim=-1, largest=False)
                    neighbor_lbl = lv[knn_idx]
                    if weighted:
                        knn_dist = dist.sort(dim=-1)[0][:, :min(k, len(lv))].clamp(min=1e-10)
                        weight = 1.0 / knn_dist
                        weight = weight / weight.sum(dim=-1, keepdim=True)
                        votes = (neighbor_lbl.float() * weight).sum(dim=-1)
                        pred = (votes > 0.5).long()
                    else:
                        pred = neighbor_lbl.mode(dim=-1)[0]
                    correct += (pred == lv).sum().item()
                    total += len(lv)
            return correct / total

        bs = train_cfg["batch_size"]
        train_acc = knn_eval(train_pts, train_lbl, bs)
        val_acc = knn_eval(val_pts, val_lbl, bs)
        print(f"train_acc={train_acc:.3f} val_acc={val_acc:.3f}")
        return

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{architecture}: {n_params} params")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 0.01),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_cfg["epochs"]
    )

    # ── Training loop ──────────────────────────────────────────────────
    epochs = train_cfg["epochs"]
    batch_size = train_cfg["batch_size"]
    best_acc = 0.0

    for epoch in range(epochs):
        t0 = time.time()
        train_loss, train_acc = train_epoch(
            model, optimizer, train_pts, train_lbl, batch_size, aug_cfg, normalize
        )
        val_acc = evaluate(model, val_pts, val_lbl, batch_size, normalize)
        scheduler.step()
        dt = time.time() - t0

        status = " *" if val_acc > best_acc else ""
        if val_acc > best_acc:
            best_acc = val_acc

        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"loss={train_loss:.4f} | "
            f"train_acc={train_acc:.3f} | "
            f"val_acc={val_acc:.3f} | "
            f"time={dt:.1f}s{status}"
        )

    print(f"\nBest val accuracy: {best_acc:.4f}")

    # ── Save ───────────────────────────────────────────────────────────
    save_dir = Path(save_cfg.get("save_dir", "."))
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / save_cfg.get("checkpoint_name", "sidenet.pth")
    save_config = {"architecture": architecture}
    if architecture == "transformer":
        save_config.update({k: model_cfg[k] for k in ["d_model", "nhead", "num_layers"]})
    elif architecture == "dgcnn":
        save_config.update({k: model_cfg[k] for k in ["dgcnn_k", "dgcnn_dims", "dropout"]})
    elif architecture in ("pointnet", "pointnet2"):
        save_config["dropout"] = model_cfg["dropout"]
    torch.save({
        "model_state": model.state_dict(),
        "config": save_config,
        "best_acc": best_acc,
    }, save_path)
    print(f"Saved to {save_path}")


if __name__ == "__main__":
    main()
