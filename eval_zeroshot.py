"""
Step 2 — Measure Zero-Shot Baseline of Pretrained EigenPlaces ResNet-101 (512-D)
on the leakage-free NTUT validation dataset (`work_data/eval_dataset/`).

Evaluates:
  1. Standard Single-View VPR (`eval.py` protocol): Recall@1 / Recall@5 / Recall@10 / Recall@20 (< 25 m).
  2. 4-View Fused (N/E/S/W) Cyclic-Rotation VPR (Arduino UNO Q protocol):
     Recall@1 / Recall@3 / Recall@5 at 10 m, 25 m, 50 m + Median & P90 localization error (m).

Also initializes `checkpoints/best_model.pth` with the pretrained Zero-Shot weights
so Step 3 (`train_ntut.py`) only overwrites it if fine-tuning strictly improves Recall@1.

Usage:
  python eval_zeroshot.py --eval-dir work_data/eval_dataset --out-ckpt checkpoints/best_model.pth
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as tfm
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class SimpleImageDataset(Dataset):
    def __init__(self, paths: list[Path], crop_size: int = 512):
        self.paths = paths
        self.transform = tfm.Compose(
            [
                tfm.Resize((crop_size, crop_size)),
                tfm.ToTensor(),
                tfm.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), idx


def parse_meta(path: Path) -> dict[str, Any]:
    parts = path.name.split("@")
    return {
        "path": path,
        "utm_e": float(parts[1]),
        "utm_n": float(parts[2]),
        "lat": float(parts[5]),
        "lon": float(parts[6]),
        "id": str(parts[7]),
        "yaw": int(parts[9]) % 360,
    }


@torch.no_grad()
def extract_descriptors(
    model: nn.Module,
    paths: list[Path],
    device: str,
    fc_output_dim: int = 512,
    crop_size: int = 512,
    batch_size: int = 32,
) -> np.ndarray:
    model.eval()
    ds = SimpleImageDataset(paths, crop_size=crop_size)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device == "cuda"),
    )
    out = np.empty((len(paths), fc_output_dim), dtype=np.float32)
    for imgs, indices in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
            desc = model(imgs)
        desc_np = desc.float().cpu().numpy()
        norms = np.linalg.norm(desc_np, axis=1, keepdims=True) + 1e-12
        out[indices.numpy()] = desc_np / norms
    return out


def evaluate_single_and_4view(
    model: nn.Module,
    eval_dir: Path,
    device: str,
    fc_output_dim: int = 512,
    crop_size: int = 512,
    positive_dist_m: float = 25.0,
) -> dict[str, Any]:
    db_paths = sorted((eval_dir / "database").glob("*.jpg"))
    q_paths = sorted((eval_dir / "queries").glob("*.jpg"))
    if not db_paths or not q_paths:
        raise FileNotFoundError(f"Missing .jpg files in {eval_dir}/database or {eval_dir}/queries")

    db_desc = extract_descriptors(model, db_paths, device, fc_output_dim, crop_size)
    q_desc = extract_descriptors(model, q_paths, device, fc_output_dim, crop_size)

    db_meta = [parse_meta(p) for p in db_paths]
    q_meta = [parse_meta(p) for p in q_paths]

    db_utms = np.array([[m["utm_e"], m["utm_n"]] for m in db_meta], dtype=np.float64)
    q_utms = np.array([[m["utm_e"], m["utm_n"]] for m in q_meta], dtype=np.float64)

    # --- 1. Standard Single-View VPR (Cosine similarity search) ---
    sims_single = q_desc @ db_desc.T  # (Nq, Ndb)
    top_indices_single = np.argsort(-sims_single, axis=1)[:, :20]

    # Pairwise Euclidean UTM distance (Nq, Ndb)
    diff = q_utms[:, None, :] - db_utms[None, :, :]
    dist_matrix = np.hypot(diff[..., 0], diff[..., 1])

    single_recalls: dict[str, float] = {}
    valid_q = 0
    hits = {1: 0, 5: 0, 10: 0, 20: 0}
    for qi in range(len(q_paths)):
        if np.min(dist_matrix[qi]) > positive_dist_m:
            continue
        valid_q += 1
        pred_dists = dist_matrix[qi, top_indices_single[qi]]
        for k in (1, 5, 10, 20):
            if np.any(pred_dists[:k] <= positive_dist_m):
                hits[k] += 1

    for k in (1, 5, 10, 20):
        single_recalls[f"R@{k}"] = round(100.0 * hits[k] / max(1, valid_q), 2)

    # --- 2. 4-View Fused (N/E/S/W) Cyclic-Rotation VPR (Arduino UNO Q mode) ---
    headings = (0, 90, 180, 270)

    def group_4views(
        metas: list[dict[str, Any]], descs: np.ndarray
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        by_id: dict[str, dict[int, int]] = defaultdict(dict)
        utm_by_id: dict[str, tuple[float, float]] = {}
        for idx, m in enumerate(metas):
            by_id[m["id"]][m["yaw"]] = idx
            utm_by_id[m["id"]] = (m["utm_e"], m["utm_n"])
        ids = sorted(lid for lid, v in by_id.items() if all(h in v for h in headings))
        emb4 = np.stack(
            [np.stack([descs[by_id[lid][h]] for h in headings], axis=0) for lid in ids],
            axis=0,
        )  # (N_loc, 4, D)
        utms = np.array([utm_by_id[lid] for lid in ids], dtype=np.float64)
        return ids, emb4, utms

    _, db_emb4, db_loc_utms = group_4views(db_meta, db_desc)
    _, q_emb4, q_loc_utms = group_4views(q_meta, q_desc)

    # Vectorized cyclic 4-rotation matching across shifts 0, 1, 2, 3
    db_flat = db_emb4.reshape(len(db_emb4), -1)  # (N_db_loc, 4*D)
    rot_scores = []
    for shift in range(4):
        q_rot = np.roll(q_emb4, shift=-shift, axis=1).reshape(len(q_emb4), -1)
        rot_scores.append((q_rot @ db_flat.T) / 4.0)
    best_4view_scores = np.max(np.stack(rot_scores, axis=0), axis=0)  # (N_q_loc, N_db_loc)
    top_loc_idx = np.argsort(-best_4view_scores, axis=1)[:, :5]

    loc_diff = q_loc_utms[:, None, :] - db_loc_utms[None, :, :]
    loc_dists = np.hypot(loc_diff[..., 0], loc_diff[..., 1])

    top1_errors = np.array([loc_dists[i, top_loc_idx[i, 0]] for i in range(len(q_emb4))])
    four_view_metrics: dict[str, float] = {
        "R@1_10m": round(float(100.0 * np.mean(top1_errors <= 10.0)), 2),
        "R@1_25m": round(float(100.0 * np.mean(top1_errors <= 25.0)), 2),
        "R@1_50m": round(float(100.0 * np.mean(top1_errors <= 50.0)), 2),
        "R@3_25m": round(
            float(
                100.0
                * np.mean([np.any(loc_dists[i, top_loc_idx[i, :3]] <= 25.0) for i in range(len(q_emb4))])
            ),
            2,
        ),
        "R@5_25m": round(
            float(
                100.0
                * np.mean([np.any(loc_dists[i, top_loc_idx[i, :5]] <= 25.0) for i in range(len(q_emb4))])
            ),
            2,
        ),
        "median_error_m": round(float(np.median(top1_errors)), 2),
        "p90_error_m": round(float(np.percentile(top1_errors, 90)), 2),
    }

    return {
        "num_db_crops": len(db_paths),
        "num_query_crops": len(q_paths),
        "num_db_locations_4view": len(db_emb4),
        "num_query_locations_4view": len(q_emb4),
        "single_view_25m": single_recalls,
        "four_view_fused": four_view_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 2: Measure Zero-Shot EigenPlaces ResNet-101 Baseline")
    parser.add_argument("--eval-dir", type=Path, default=Path("work_data/eval_dataset"))
    parser.add_argument("--backbone", type=str, default="ResNet101")
    parser.add_argument("--fc-output-dim", type=int, default=512)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--out-json", type=Path, default=Path("work_data/zeroshot_baseline.json"))
    parser.add_argument("--out-ckpt", type=Path, default=Path("checkpoints/best_model.pth"))
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Loading pretrained EigenPlaces ({args.backbone}, {args.fc_output_dim}-D) on {device}...")
    model = torch.hub.load(
        "gmberton/eigenplaces",
        "get_trained_model",
        backbone=args.backbone,
        fc_output_dim=args.fc_output_dim,
        trust_repo=True,
    ).to(device)

    metrics = evaluate_single_and_4view(
        model,
        args.eval_dir,
        device=device,
        fc_output_dim=args.fc_output_dim,
        crop_size=args.crop_size,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_ckpt)

    sv = metrics["single_view_25m"]
    fv = metrics["four_view_fused"]
    print("\n" + "=" * 68)
    print(f"  STEP 2 COMPLETE — ZERO-SHOT BASELINE ({args.backbone}, {args.fc_output_dim}-D)")
    print("=" * 68)
    print(f"  Single-View (<25m) : R@1={sv['R@1']:.2f}% | R@5={sv['R@5']:.2f}% | R@10={sv['R@10']:.2f}%")
    print(
        f"  4-View N/E/S/W     : R@1(<10m)={fv['R@1_10m']:.2f}% | R@1(<25m)={fv['R@1_25m']:.2f}% | "
        f"R@3(<25m)={fv['R@3_25m']:.2f}%"
    )
    print(f"  4-View Error (m)   : Median={fv['median_error_m']:.2f} m | P90={fv['p90_error_m']:.2f} m")
    print(f"  Baseline checkpoint: {args.out_ckpt}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
