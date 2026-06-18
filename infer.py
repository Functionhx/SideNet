#!/usr/bin/env python3
"""Run trained SideNet/DGCNN on perception data and compare with GT labels.

Usage:
    python infer.py --ckpt output/sidenet_ckpt/dgcnn.pth --data-dir output/sidenet_data/FSE22
    python infer.py --ckpt ... --data-dir ... --no-gt   # predict only, no labels
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sidenet import DGCNN, SideNet, PointNet2, PointNet


def load_checkpoint(path: str, device: str = "cuda"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    arch = cfg.get("architecture", "transformer")

    if arch == "dgcnn":
        model = DGCNN(input_dim=4, k=cfg.get("dgcnn_k", 16),
                      hidden_dims=cfg.get("dgcnn_dims", [64, 64, 128]),
                      dropout=cfg.get("dropout", 0.1))
    elif arch == "pointnet2":
        model = PointNet2(input_dim=4, dropout=cfg.get("dropout", 0.1))
    elif arch == "pointnet":
        model = PointNet(input_dim=4, dropout=cfg.get("dropout", 0.1))
    else:
        model = SideNet(input_mode="xyzs", d_model=cfg.get("d_model", 64),
                        nhead=cfg.get("nhead", 4), num_layers=cfg.get("num_layers", 3))

    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    print(f"Loaded {arch} (best val acc: {ckpt.get('best_acc', '?')})")
    return model, arch


def load_frames(data_dir: str):
    """Load all cloud_*.txt files from a directory (flat or subdirs)."""
    data_dir = Path(data_dir)
    frames_pts, frames_lbl, frame_names = [], [], []

    if (data_dir / "cloud_0.txt").exists():
        files = sorted(data_dir.glob("cloud_*.txt"),
                       key=lambda p: int(p.stem.split("_")[1]))
    else:
        files = []
        for sub in sorted(data_dir.iterdir()):
            if sub.is_dir():
                files.extend(sorted(sub.glob("cloud_*.txt"),
                                    key=lambda p: int(p.stem.split("_")[1])))
        files.sort(key=lambda p: (p.parent.name, int(p.stem.split("_")[1])))

    for cf in files:
        pts_list, lbl_list = [], []
        with open(cf) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                x, y, z = map(float, parts[:3])
                nt = parts[-1] if len(parts) > 7 else ""
                if "Left" in nt:
                    side = 0
                elif "Right" in nt:
                    side = 1
                else:
                    continue
                pts_list.append([x, y, z, 1.0])
                lbl_list.append(side)
        if pts_list:
            frames_pts.append(torch.tensor(pts_list, dtype=torch.float32))
            frames_lbl.append(torch.tensor(lbl_list, dtype=torch.long))
            frame_names.append(str(cf.relative_to(data_dir)))

    return frames_pts, frames_lbl, frame_names


@torch.no_grad()
def infer_all(model, frames_pts, frames_lbl, frame_names, device="cuda"):
    correct, total = 0, 0
    l_to_r, r_to_l = 0, 0
    per_frame = []

    for pts, lbl, name in zip(frames_pts, frames_lbl, frame_names):
        pts, lbl = pts.to(device), lbl.to(device)
        logits = model(pts)
        pred = logits.argmax(dim=-1)

        n_correct = (pred == lbl).sum().item()
        n_t = len(lbl)
        correct += n_correct
        total += n_t
        per_frame.append((name, n_correct / n_t))
        l_to_r += ((lbl == 0) & (pred == 1)).sum().item()
        r_to_l += ((lbl == 1) & (pred == 0)).sum().item()

    return correct, total, l_to_r, r_to_l, per_frame


def main():
    parser = argparse.ArgumentParser(description="SideNet/DGCNN inference")
    parser.add_argument("--ckpt", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--data-dir", required=True,
                        help="Root dir with cloud_*.txt (flat or track subdirs)")
    parser.add_argument("--no-gt", action="store_true",
                        help="No GT labels (prediction only, print results)")
    args = parser.parse_args()

    model, arch = load_checkpoint(args.ckpt)
    frames_pts, frames_lbl, frame_names = load_frames(args.data_dir)

    print(f"Frames: {len(frames_pts)}, cones: {sum(p.shape[0] for p in frames_pts)}")

    if args.no_gt:
        for pts, name in zip(frames_pts, frame_names):
            pts = pts.cuda()
            pred = model(pts).argmax(dim=-1).cpu().numpy()
            n_left = (pred == 0).sum()
            n_right = (pred == 1).sum()
            print(f"  {name}: {len(pred)} cones → {n_left} Left, {n_right} Right")
        return

    correct, total, l2r, r2l, per_frame = infer_all(
        model, frames_pts, frames_lbl, frame_names)

    accs = np.array([a for _, a in per_frame])
    print(f"\n{'='*50}")
    print(f"Overall:  {correct}/{total} = {correct/total:.4f}")
    print(f"Per-frame: min={accs.min():.4f} mean={accs.mean():.4f} max={accs.max():.4f}")
    print(f"Confusion: Left→Right={l2r}  Right→Left={r2l}")

    # Show 5 worst frames
    print(f"\nWorst 5 frames:")
    for name, acc in sorted(per_frame, key=lambda x: x[1])[:5]:
        print(f"  {acc:.3f}  {name}")


if __name__ == "__main__":
    main()
