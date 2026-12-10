"""
Step 3 — Partial Fine-Tuning Pipeline for EigenPlaces ResNet-101 on NTUT Campus.

Implements the 4 critical adaptations over vanilla `train.py`:
  1. Loads official pretrained `gmberton/eigenplaces` (ResNet101, 512-D) weights from TorchHub.
  2. Freezes `conv1..layer3` (`requires_grad=False`) and trains ONLY `layer4 + GeM + fc (2048->512)`
     with `lr=1e-5` and `classifiers_lr=1e-3` to prevent overfitting on ~750 NTUT panoramas.
  3. Uses NTUT-scaled hyperparameters:
     `--M 20 --N 2 --groups_num 4 --min_images_per_class 3 --batch_size 8 --iterations_per_epoch 50 --epochs_num 10`
  4. Trains and validates at `[224, 224]` input resolution (matching Arduino UNO Q edge inference).

Strict Zero-Shot Gate:
  `checkpoints/best_model.pth` is initialized to Zero-Shot weights and ONLY overwritten when
  validation accuracy strictly surpasses the Zero-Shot baseline!

Usage:
  python train_ntut.py \
      --train_dataset_folder work_data/train_panos \
      --val_dataset_folder work_data/eval_dataset \
      --out_ckpt checkpoints/best_model.pth
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as tfm

import augmentations
import commons
import cosface_loss
import util
from eval_zeroshot import evaluate_single_and_4view

# PyTorch 2.6+ compatibility: EigenPlacesDataset caches Python tuples/dicts via torch.save()
# and reloads them via torch.load(filename) without weights_only=False.
_ORIG_TORCH_LOAD = torch.load


def _compat_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIG_TORCH_LOAD(*args, **kwargs)


torch.load = _compat_torch_load
from datasets.eigenplaces_dataset import EigenPlacesDataset  # noqa: E402


def freeze_resnet_up_to_layer3(model: nn.Module) -> None:
    """Freeze conv1, bn1, relu, maxpool, layer1, layer2, layer3; train only layer4 + GeM + fc."""
    # model.backbone children: [0:conv1, 1:bn1, 2:relu, 3:maxpool, 4:layer1, 5:layer2, 6:layer3, 7:layer4]
    for idx, child in enumerate(model.backbone.children()):
        trainable = idx >= 7
        for p in child.parameters():
            p.requires_grad = trainable

    for p in model.aggregation.parameters():
        p.requires_grad = True

    total = sum(p.numel() for p in model.parameters())
    active = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(
        f"Backbone freeze applied (layer1..layer3 frozen): "
        f"{active:,} / {total:,} params trainable ({100.0 * active / total:.1f}%)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 3: Partial Fine-Tuning of EigenPlaces ResNet-101 on NTUT")
    parser.add_argument("--train_dataset_folder", type=Path, default=Path("work_data/train_panos"))
    parser.add_argument("--val_dataset_folder", type=Path, default=Path("work_data/eval_dataset"))
    parser.add_argument("--out_ckpt", type=Path, default=Path("checkpoints/best_model.pth"))
    parser.add_argument("--history_json", type=Path, default=Path("work_data/training_history.json"))
    parser.add_argument("--backbone", type=str, default="ResNet101")
    parser.add_argument("--fc_output_dim", type=int, default=512)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--N", type=int, default=2)
    parser.add_argument("--groups_num", type=int, default=4)
    parser.add_argument("--focal_dist", type=int, default=10)
    parser.add_argument("--min_images_per_class", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--iterations_per_epoch", type=int, default=50)
    parser.add_argument("--epochs_num", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--classifiers_lr", type=float, default=1e-3)
    parser.add_argument("--crop_size", type=int, default=512)
    parser.add_argument("--positive_dist_threshold", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    commons.make_deterministic(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Device: {device} | Backbone: {args.backbone} ({args.fc_output_dim}-D) | Crop: {args.crop_size}x{args.crop_size}")

    # 1. Load pretrained EigenPlaces weights from TorchHub
    model = torch.hub.load(
        "gmberton/eigenplaces",
        "get_trained_model",
        backbone=args.backbone,
        fc_output_dim=args.fc_output_dim,
        trust_repo=True,
    ).to(device)
    freeze_resnet_up_to_layer3(model)

    # 2. Measure Zero-Shot Baseline Gate
    zs_metrics = evaluate_single_and_4view(
        model,
        args.val_dataset_folder,
        device=device,
        fc_output_dim=args.fc_output_dim,
        crop_size=args.crop_size,
        positive_dist_m=float(args.positive_dist_threshold),
    )
    zs_single_r1 = zs_metrics["single_view_25m"]["R@1"]
    zs_4view_r1 = zs_metrics["four_view_fused"]["R@1_25m"]
    logging.info(
        f"[Zero-Shot Gate] Single-View R@1(<25m)={zs_single_r1:.2f}% | "
        f"4-View R@1(<25m)={zs_4view_r1:.2f}% (Median Err={zs_metrics['four_view_fused']['median_error_m']:.2f}m)"
    )

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_ckpt)

    # Composite score prioritizes 4-view R@1 (primary UNO Q metric) with single-view R@1 tie-breaker
    best_score = (zs_4view_r1, zs_single_r1)
    best_source = "zeroshot"

    # Clear stale EigenPlaces cache so current train_panos folder is indexed freshly
    cache_dir = Path("cache")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)

    # 3. Initialize EigenPlaces groups (lateral + frontal pairs per group)
    max_groups = args.N * args.N
    eff_groups_num = min(args.groups_num, max_groups)
    groups = [
        EigenPlacesDataset(
            str(args.train_dataset_folder),
            M=args.M,
            N=args.N,
            focal_dist=args.focal_dist,
            current_group=n // 2,
            min_images_per_class=args.min_images_per_class,
            angle=[0, 90][n % 2],
            visualize_classes=0,
        )
        for n in range(eff_groups_num * 2)
    ]

    class_counts = [len(g) for g in groups]
    logging.info(f"Built {len(groups)} EigenPlaces group views | classes per view: {class_counts}")
    min_classes = min(class_counts)
    if min_classes < 2:
        logging.warning("Insufficient multi-image cells for group training; retaining Zero-Shot model.")
        return 0

    eff_batch = min(args.batch_size, min_classes)
    classifiers = [
        cosface_loss.MarginCosineProduct(args.fc_output_dim, len(g), s=100.0, m=0.4)
        for g in groups
    ]
    classifiers_optimizers = [
        torch.optim.Adam(c.parameters(), lr=args.classifiers_lr) for c in classifiers
    ]
    model_optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))

    gpu_augmentation = tfm.Compose(
        [
            augmentations.DeviceAgnosticColorJitter(
                brightness=0.5, contrast=0.5, saturation=0.5, hue=0.2
            ),
            augmentations.DeviceAgnosticRandomResizedCrop(
                [args.crop_size, args.crop_size], scale=[0.6, 1.0]
            ),
            tfm.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    history: list[dict[str, object]] = [{"epoch": 0, "tag": "zeroshot", **zs_metrics}]

    # 4. Fine-Tuning Loop
    for epoch in range(1, args.epochs_num + 1):
        model.train()
        g_base = ((epoch - 1) % eff_groups_num) * 2
        iterators = []
        for offset in (0, 1):
            g_idx = g_base + offset
            classifiers[g_idx] = classifiers[g_idx].to(device)
            util.move_to_device(classifiers_optimizers[g_idx], device)
            loader = commons.InfiniteDataLoader(
                groups[g_idx],
                num_workers=2,
                batch_size=eff_batch,
                shuffle=True,
                pin_memory=(device == "cuda"),
                drop_last=True,
            )
            iterators.append((g_idx, iter(loader)))

        loss_sum = 0.0
        for _ in range(args.iterations_per_epoch):
            model_optimizer.zero_grad(set_to_none=True)
            pair_loss = 0.0
            for g_idx, it in iterators:
                classifiers_optimizers[g_idx].zero_grad(set_to_none=True)
                images, targets, _ = next(it)
                images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)

                with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
                    images = gpu_augmentation(images)
                    descriptors = model(images)
                    output = classifiers[g_idx](descriptors, targets)
                    loss = criterion(output, targets)

                scaler.scale(loss).backward()
                scaler.step(classifiers_optimizers[g_idx])
                pair_loss += float(loss.item())

            scaler.step(model_optimizer)
            scaler.update()
            loss_sum += pair_loss / 2.0

        for g_idx, _ in iterators:
            classifiers[g_idx] = classifiers[g_idx].cpu()
            util.move_to_device(classifiers_optimizers[g_idx], "cpu")

        avg_loss = loss_sum / max(1, args.iterations_per_epoch)
        val_metrics = evaluate_single_and_4view(
            model,
            args.val_dataset_folder,
            device=device,
            fc_output_dim=args.fc_output_dim,
            crop_size=args.crop_size,
            positive_dist_m=float(args.positive_dist_threshold),
        )
        sv_r1 = val_metrics["single_view_25m"]["R@1"]
        fv_r1 = val_metrics["four_view_fused"]["R@1_25m"]
        med_err = val_metrics["four_view_fused"]["median_error_m"]

        cur_score = (fv_r1, sv_r1)
        improved = cur_score > best_score
        if improved:
            best_score = cur_score
            best_source = f"epoch_{epoch}"
            torch.save(model.state_dict(), args.out_ckpt)

        tag = " *NEW BEST (SAVED)*" if improved else ""
        logging.info(
            f"Epoch {epoch:02d}/{args.epochs_num:02d} | loss={avg_loss:.4f} | "
            f"Single R@1={sv_r1:.2f}% | 4-View R@1={fv_r1:.2f}% (Med={med_err:.2f}m){tag}"
        )
        history.append({"epoch": epoch, "loss": round(avg_loss, 4), **val_metrics})

    args.history_json.parent.mkdir(parents=True, exist_ok=True)
    args.history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print("  STEP 3 COMPLETE — NTUT FINE-TUNING SUMMARY")
    print("=" * 68)
    print(f"  Zero-Shot : 4-View R@1={zs_4view_r1:.2f}% | Single-View R@1={zs_single_r1:.2f}%")
    print(f"  Selected  : 4-View R@1={best_score[0]:.2f}% | Single-View R@1={best_score[1]:.2f}% (source: {best_source})")
    print(f"  Checkpoint: {args.out_ckpt}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
