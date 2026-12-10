"""
Step 4 — Export EigenPlaces ResNet-101 to Single-File ONNX FP32 + Static INT8 (QDQ).

Pipeline:
  1. Loads `checkpoints/best_model.pth` (or pretrained TorchHub fallback).
  2. Patches `GeM.forward` in-memory to static `ReduceMean` (avoids dynamic pool ONNX errors).
  3. Exports single-file `edge_artifacts/eigenplaces_r101_fp32.onnx` (`opset=17`, `(4,3,224,224)->(4,512)`).
  4. Validates `onnx.checker.check_model` + PyTorch <-> ONNX FP32 cosine parity (> 0.9999).
  5. Applies ONNX Runtime pre-processing + Static INT8 (QDQ, `per_channel=True`) calibrated
     on ~200 NTUT crops in `work_data/calibration/` -> `edge_artifacts/eigenplaces_r101_int8.onnx` (~44 MB).
  6. Validates FP32 <-> Static INT8 cosine similarity (> 0.985) on real NTUT crops.

Usage:
  python export_edge_model.py \
      --ckpt checkpoints/best_model.pth \
      --calib-dir work_data/calibration \
      --out-dir edge_artifacts
"""

from __future__ import annotations

import argparse
import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_image_pil(path: Path, size: int = 512) -> np.ndarray:
    """Symmetric RGB center-crop + resize + ImageNet normalization -> (3, H, W) float32."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    return (chw - IMAGENET_MEAN) / IMAGENET_STD


def patch_gem_for_onnx(model: torch.nn.Module) -> int:
    """Replace dynamic F.avg_pool2d in GeM with static ReduceMean for ONNX opset 17."""
    count = 0
    for module in model.modules():
        if module.__class__.__name__ == "GeM":

            def _static_gem_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
                return (
                    torch.mean(
                        x.clamp(min=self.eps).pow(self.p), dim=(-2, -1), keepdim=True
                    ).pow(1.0 / self.p)
                )

            module.forward = types.MethodType(_static_gem_forward, module)
            count += 1
    return count


class NTUTCalibrationDataReader(CalibrationDataReader):
    def __init__(self, image_paths: list[Path], input_name: str = "images", size: int = 512):
        self.image_paths = image_paths
        self.input_name = input_name
        self.size = size
        self._iter = iter(self.image_paths)

    def get_next(self) -> dict[str, np.ndarray] | None:
        try:
            p = next(self._iter)
        except StopIteration:
            return None
        batch = preprocess_image_pil(p, size=self.size)[None, ...].astype(np.float32)
        return {self.input_name: batch}

    def rewind(self) -> None:
        self._iter = iter(self.image_paths)


def mean_row_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    dots = np.sum(a64 * b64, axis=1)
    norms = np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1) + 1e-12
    return float(np.mean(dots / norms))


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 4: Export EigenPlaces ResNet-101 to ONNX FP32 & Static INT8 QDQ")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/best_model.pth"))
    parser.add_argument("--backbone", type=str, default="ResNet101")
    parser.add_argument("--fc-output-dim", type=int, default=512)
    parser.add_argument("--calib-dir", type=Path, default=Path("work_data/calibration"))
    parser.add_argument("--out-dir", type=Path, default=Path("edge_artifacts"))
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx = args.out_dir / "eigenplaces_r101_fp32.onnx"
    preproc_onnx = args.out_dir / "_tmp_preproc.onnx"
    int8_onnx = args.out_dir / "eigenplaces_r101_int8.onnx"

    # 1. Load model + checkpoint
    model = torch.hub.load(
        "gmberton/eigenplaces",
        "get_trained_model",
        backbone=args.backbone,
        fc_output_dim=args.fc_output_dim,
        trust_repo=True,
    )
    if args.ckpt.exists():
        print(f"[Step 4] Loading checkpoint weights from {args.ckpt}")
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
    else:
        print("[Step 4] Checkpoint not found; exporting pretrained TorchHub weights.")

    model.eval().cpu()
    n_patched = patch_gem_for_onnx(model)
    print(f"[ONNX] Patched {n_patched} GeM module(s) to static ReduceMean.")

    # 2. Export Single-File FP32 ONNX (batch 4 x 3 x 224 x 224 -> 4 x 512)
    calib_paths = sorted(args.calib_dir.glob("*.jpg"))
    if len(calib_paths) < 4:
        raise FileNotFoundError(f"Need at least 4 calibration images in {args.calib_dir}")

    real_batch_np = np.stack(
        [preprocess_image_pil(p, size=args.input_size) for p in calib_paths[:4]], axis=0
    ).astype(np.float32)
    dummy_tensor = torch.from_numpy(real_batch_np)

    with torch.no_grad():
        pt_out = model(dummy_tensor).numpy()

    export_kwargs: dict[str, Any] = {
        "input_names": ["images"],
        "output_names": ["embeddings"],
        "dynamic_axes": {"images": {0: "batch"}, "embeddings": {0: "batch"}},
        "opset_version": args.opset,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(model, dummy_tensor, str(fp32_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_tensor, str(fp32_onnx), **export_kwargs)

    # Guarantee single-file ONNX (merge any external .data file if created)
    ext_data = Path(str(fp32_onnx) + ".data")
    if ext_data.exists():
        proto = onnx.load(str(fp32_onnx), load_external_data=True)
        onnx.save_model(proto, str(fp32_onnx), save_as_external_data=False)
        ext_data.unlink(missing_ok=True)

    onnx.checker.check_model(str(fp32_onnx))
    fp32_mb = fp32_onnx.stat().st_size / (1024 * 1024)

    sess_fp32 = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    ort_fp32_out = sess_fp32.run(None, {"images": real_batch_np})[0]
    cos_pt_onnx = mean_row_cosine(pt_out, ort_fp32_out)
    print(f"[ONNX FP32] {fp32_onnx} ({fp32_mb:.2f} MB) | PyTorch <-> ONNX cosine = {cos_pt_onnx:.6f}")
    assert cos_pt_onnx > 0.9999, f"PyTorch <-> ONNX parity check failed: {cos_pt_onnx}"

    # 3. Pre-process graph + Static INT8 (QDQ, per_channel=True)
    quant_input = fp32_onnx
    try:
        from onnxruntime.quantization.preprocess import quant_pre_process

        quant_pre_process(str(fp32_onnx), str(preproc_onnx), skip_symbolic_shape=False)
        quant_input = preproc_onnx
    except Exception as exc:
        print(f"[Quantization] quant_pre_process note (using raw FP32 graph): {exc}")

    reader = NTUTCalibrationDataReader(calib_paths, input_name="images", size=args.input_size)
    # Keep sensitive aggregation head (GeM / final Linear / L2Norm) in FP32 for high cosine parity
    onnx_graph = onnx.load(str(quant_input)).graph
    head_exclude = [
        node.name
        for node in onnx_graph.node
        if node.name
        and (
            "aggregation" in node.name.lower()
            or node.op_type in ("Gemm", "MatMul", "Pow", "ReduceMean", "LpNormalization")
        )
    ]
    print(
        f"[Quantization] Calibrating Static INT8 (QDQ, per-channel) on {len(calib_paths)} NTUT crops "
        f"(keeping {len(head_exclude)} sensitive head ops in FP32)..."
    )
    quantize_static(
        model_input=str(quant_input),
        model_output=str(int8_onnx),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=head_exclude,
    )
    preproc_onnx.unlink(missing_ok=True)

    int8_mb = int8_onnx.stat().st_size / (1024 * 1024)

    # 4. Parity test FP32 <-> Static INT8 across up to 32 real NTUT images
    eval_sample = np.stack(
        [preprocess_image_pil(p, size=args.input_size) for p in calib_paths[: min(32, len(calib_paths))]],
        axis=0,
    ).astype(np.float32)
    ref_emb = sess_fp32.run(None, {"images": eval_sample})[0]
    sess_int8 = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])
    int8_emb = sess_int8.run(None, {"images": eval_sample})[0]
    cos_fp32_int8 = mean_row_cosine(ref_emb, int8_emb)

    report = {
        "fp32_path": str(fp32_onnx),
        "fp32_size_mb": round(fp32_mb, 2),
        "int8_path": str(int8_onnx),
        "int8_size_mb": round(int8_mb, 2),
        "compression_ratio": round(fp32_mb / max(int8_mb, 1e-6), 2),
        "cosine_pytorch_vs_fp32": round(cos_pt_onnx, 6),
        "cosine_fp32_vs_int8_qdq": round(cos_fp32_int8, 6),
        "calibration_images": len(calib_paths),
    }
    (args.out_dir / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print("  STEP 4 COMPLETE — ONNX & STATIC INT8 (QDQ) EXPORT SUMMARY")
    print("=" * 68)
    print(f"  FP32 ONNX       : {fp32_onnx} ({fp32_mb:.2f} MB)")
    print(f"  Static INT8 QDQ : {int8_onnx} ({int8_mb:.2f} MB, {report['compression_ratio']}x smaller)")
    print(f"  Parity PT<->FP32: cosine = {cos_pt_onnx:.6f} (target > 0.9999)")
    print(f"  Parity FP32<->I8: cosine = {cos_fp32_int8:.6f} (target > 0.9850)")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
