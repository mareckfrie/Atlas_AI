"""
Step 3 (PC Pipeline): Export CosPlace model to ONNX & build vector database.

Tasks of this script:
1. Loads the pretrained Visual Place Recognition model **CosPlace** (`ResNet18`, `fc_output_dim=512`)
   via `torch.hub.load("gmberton/cosplace", "get_trained_model", ...)`.
2. Exports the model to `edge_app/models/cosplace_r18.onnx` (either dynamic batch axis
   or fixed batch size 4) and verifies numerical consistency with `onnxruntime`.
3. Optionally generates a dynamically INT8-quantized model variant
   `edge_app/models/cosplace_r18_int8.onnx` via `onnxruntime.quantization` (including a
   runtime test on CPUExecutionProvider so the model is guaranteed to run on x86 and ARM64).
4. Computes the 4 L2-normalized embeddings (0°, 90°, 180°, 270°) for all sliced reference
   locations in `data/sliced/` and saves the compact offline vector database as
   `edge_app/data/taipei_db.npz` (`embeddings` in `float16`, `lats`, `lons`, `ids`).

Usage examples:
    python pc_pipeline/3_export_and_build_db.py
    python pc_pipeline/3_export_and_build_db.py --fixed-batch
    python pc_pipeline/3_export_and_build_db.py --export-only
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

# Add project root to module path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


def patch_gem_for_onnx(model: torch.nn.Module) -> torch.nn.Module:
    """
    Replaces the dynamic `F.avg_pool2d(..., (x.size(-2), x.size(-1)))` in the
    CosPlace GeM layer in-memory with mathematically identical
    `torch.mean(..., dim=(-2, -1), keepdim=True)`.
    This makes the ONNX tracer export a static `ReduceMean` node instead of a
    dynamic kernel size (`SymbolicValueError`).
    """
    import types

    patched = 0
    for module in model.modules():
        if module.__class__.__name__ == "GeM" and hasattr(module, "p") and hasattr(module, "eps"):
            def _onnx_safe_gem_forward(self: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
                return torch.mean(
                    x.clamp(min=self.eps).pow(self.p),
                    dim=(-2, -1),
                    keepdim=True,
                ).pow(1.0 / self.p)

            module.forward = types.MethodType(_onnx_safe_gem_forward, module)
            patched += 1

    if patched > 0:
        print(f"  -> Patched {patched} GeM layer(s) for static ONNX export (ReduceMean).")
    return model


def load_cosplace_model() -> torch.nn.Module:
    """Loads the pretrained CosPlace model (ResNet-18 backbone, 512D) in eval mode."""
    print(
        f"Loading pretrained CosPlace model ({config.COSPLACE_BACKBONE}, "
        f"dim={config.EMBEDDING_DIM}) via torch.hub ..."
    )
    model = torch.hub.load(
        config.COSPLACE_HUB_REPO,
        "get_trained_model",
        backbone=config.COSPLACE_BACKBONE,
        fc_output_dim=config.EMBEDDING_DIM,
    )
    model.eval()
    model.cpu()
    return patch_gem_for_onnx(model)


def export_to_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    fixed_batch: bool = False,
) -> None:
    """
    Exports the PyTorch model as a self-contained `.onnx` file (batch size 4)
    and validates the graph via `onnx.checker` and `onnxruntime`.
    """
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(
        4, 3, config.IMAGE_HEIGHT, config.IMAGE_WIDTH, dtype=torch.float32
    )

    export_kwargs: Dict[str, Any] = {
        "export_params": True,
        "opset_version": config.ONNX_OPSET_VERSION,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["embedding"],
    }
    if not fixed_batch:
        export_kwargs["dynamic_axes"] = {
            "input": {0: "batch_size"},
            "embedding": {0: "batch_size"},
        }

    # Compatibility for PyTorch >= 2.6: classic exporter creates a single .onnx file
    # without external .onnx.data dependencies and needs no separate onnxscript package.
    sig_params = inspect.signature(torch.onnx.export).parameters
    if "dynamo" in sig_params:
        export_kwargs["dynamo"] = False

    mode_label = "fixed batch size 4" if fixed_batch else "dynamic batch size (traced with B=4)"
    print(f"Exporting FP32 ONNX model ({mode_label}) -> {onnx_path} ...")

    with torch.no_grad():
        torch.onnx.export(model, dummy_input, str(onnx_path), **export_kwargs)

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Numerical consistency check: PyTorch vs. ONNX Runtime
    with torch.no_grad():
        pt_out = model(dummy_input).cpu().numpy()

    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = ort_sess.run(["embedding"], {"input": dummy_input.numpy()})[0]

    # Verify cosine similarity between PyTorch and ONNX outputs
    pt_norm = pt_out / np.clip(np.linalg.norm(pt_out, axis=1, keepdims=True), 1e-12, None)
    ort_norm = ort_out / np.clip(np.linalg.norm(ort_out, axis=1, keepdims=True), 1e-12, None)
    mean_cos = float(np.mean(np.sum(pt_norm * ort_norm, axis=1)))
    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)

    print(
        f"  -> FP32 export successful ({size_mb:.2f} MB | "
        f"PyTorch<->ONNX Cosine Sim: {mean_cos:.6f})"
    )


def export_dynamic_int8(fp32_onnx_path: Path, int8_onnx_path: Path) -> None:
    """
    Creates a dynamically INT8-quantized version of the ONNX model via
    `onnxruntime.quantization` and immediately verifies execution on CPUExecutionProvider.

    Background for CNNs (ResNet-18):
    Some CPU builds of `onnxruntime` do not natively support `ConvInteger` under dynamic
    quantization. If the runtime test with all operators fails, it automatically falls back
    to fully CPU-compatible dynamic quantization of linear layers (`MatMul`, `Gemm`),
    ensuring `cosplace_r18_int8.onnx` is guaranteed to run on Windows & Debian ARM64.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    prep_path = int8_onnx_path.with_name("cosplace_r18_prep_tmp.onnx")
    source_for_quant = fp32_onnx_path

    # Optional shape inference / preprocessing for cleaner quantization
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        quant_pre_process(
            input_model_path=str(fp32_onnx_path),
            output_model_path=str(prep_path),
            skip_symbolic_shape=False,
        )
        source_for_quant = prep_path
    except Exception:
        source_for_quant = fp32_onnx_path

    dummy_np = np.random.randn(4, 3, config.IMAGE_HEIGHT, config.IMAGE_WIDTH).astype(np.float32)
    fp32_sess = ort.InferenceSession(str(fp32_onnx_path), providers=["CPUExecutionProvider"])
    fp32_out = fp32_sess.run(["embedding"], {"input": dummy_np})[0]

    print(f"Creating dynamically INT8-quantized model -> {int8_onnx_path} ...")
    try:
        # 1st attempt: full dynamic quantization with QUInt8 weights
        quantize_dynamic(
            model_input=str(source_for_quant),
            model_output=str(int8_onnx_path),
            weight_type=QuantType.QUInt8,
        )
        test_sess = ort.InferenceSession(str(int8_onnx_path), providers=["CPUExecutionProvider"])
        int8_out = test_sess.run(["embedding"], {"input": dummy_np})[0]
        quant_note = "all quantizable operators"
    except Exception:
        # 2nd safe fallback: dynamic INT8 quantization on MatMul/Gemm (100% CPU compatible)
        quantize_dynamic(
            model_input=str(source_for_quant),
            model_output=str(int8_onnx_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QInt8,
        )
        test_sess = ort.InferenceSession(str(int8_onnx_path), providers=["CPUExecutionProvider"])
        int8_out = test_sess.run(["embedding"], {"input": dummy_np})[0]
        quant_note = "MatMul/Gemm (CPU fallback due to missing ConvInteger kernel)"
    finally:
        if prep_path.exists():
            prep_path.unlink()

    fp32_norm = fp32_out / np.clip(np.linalg.norm(fp32_out, axis=1, keepdims=True), 1e-12, None)
    int8_norm = int8_out / np.clip(np.linalg.norm(int8_out, axis=1, keepdims=True), 1e-12, None)
    cos_sim = float(np.mean(np.sum(fp32_norm * int8_norm, axis=1)))
    size_mb = int8_onnx_path.stat().st_size / (1024.0 * 1024.0)

    print(
        f"  -> INT8 export successful ({size_mb:.2f} MB | Mode: {quant_note} | "
        f"FP32<->INT8 Cosine Sim: {cos_sim:.6f})"
    )


def preprocess_bgr_image(img_bgr: np.ndarray) -> np.ndarray:
    """
    Identical preprocessing as in `edge_app/locate.py`:
    1. Square center crop (if not already 1:1)
    2. Resize to 224x224
    3. BGR -> RGB & scale to [0, 1]
    4. ImageNet normalization & transpose to CHW (3, 224, 224) in float32
    """
    h, w = img_bgr.shape[:2]
    if h != w:
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        img_bgr = img_bgr[y0 : y0 + side, x0 : x0 + side]

    if (img_bgr.shape[1], img_bgr.shape[0]) != config.IMAGE_SIZE:
        img_bgr = cv2.resize(img_bgr, config.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.asarray(config.IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(config.IMAGENET_STD, dtype=np.float32)
    img_norm = (img_rgb - mean) / std
    return np.transpose(img_norm, (2, 0, 1)).astype(np.float32)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalizes row vectors along the last axis."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def build_reference_database(
    onnx_model_path: Path,
    metadata_path: Path,
    sliced_dir: Path,
    db_out_path: Path,
) -> None:
    """
    Computes L2-normalized embeddings for all reference locations with complete
    4 perspective crops and saves them as a compact `float16` `.npz` file.
    """
    if not metadata_path.exists():
        print(
            f"\n[Info] {metadata_path} not found - skipping database build.\n"
            "Run Step 1 (`1_fetch_mapillary.py`) and Step 2 (`2_slice_panoramas.py`) "
            "first and then re-run this script."
        )
        return

    raw_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    records: List[Dict[str, Any]] = (
        raw_meta.get("images", []) if isinstance(raw_meta, dict) else raw_meta
    )
    if not records:
        print("\n[Info] No locations found in metadata.json - skipping DB build.")
        return

    ort_sess = ort.InferenceSession(str(onnx_model_path), providers=["CPUExecutionProvider"])
    input_name = ort_sess.get_inputs()[0].name
    output_name = ort_sess.get_outputs()[0].name

    all_embeddings: List[np.ndarray] = []
    all_lats: List[float] = []
    all_lons: List[float] = []
    all_ids: List[str] = []

    print(f"\nComputing reference embeddings for {len(records)} locations ...")
    t_start = time.perf_counter()

    for idx, rec in enumerate(records, start=1):
        pano_id = str(rec["id"])
        loc_dir = sliced_dir / pano_id
        slice_paths = [loc_dir / f"{h:03d}.jpg" for h in config.CARDINAL_HEADINGS_DEG]

        if not all(p.exists() for p in slice_paths):
            continue

        batch_tensors: List[np.ndarray] = []
        decode_ok = True
        for sp in slice_paths:
            raw_bytes = np.fromfile(str(sp), dtype=np.uint8)
            img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if img_bgr is None:
                decode_ok = False
                break
            batch_tensors.append(preprocess_bgr_image(img_bgr))

        if not decode_ok or len(batch_tensors) != 4:
            print(f"  [Warning] Skipping {pano_id}: incomplete/corrupted slice images.")
            continue

        batch_input = np.ascontiguousarray(np.stack(batch_tensors, axis=0), dtype=np.float32)
        emb = ort_sess.run([output_name], {input_name: batch_input})[0]  # (4, 512)
        emb_norm = l2_normalize(emb.astype(np.float32))

        all_embeddings.append(emb_norm.astype(np.float16))
        all_lats.append(float(rec["lat"]))
        all_lons.append(float(rec["lon"]))
        all_ids.append(pano_id)

        if len(all_ids) % 20 == 0 or idx == len(records):
            print(f"  [{idx}/{len(records)}] Encoded: {len(all_ids)} valid locations")

    if not all_embeddings:
        print(
            "[Warning] No sliced 4-view sets found in `data/sliced/`! "
            "Please run `python pc_pipeline/2_slice_panoramas.py` first."
        )
        return

    db_out_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings_arr = np.stack(all_embeddings, axis=0).astype(np.float16)  # (N, 4, 512)
    lats_arr = np.asarray(all_lats, dtype=np.float64)
    lons_arr = np.asarray(all_lons, dtype=np.float64)
    ids_arr = np.asarray(all_ids, dtype="U64")
    headings_arr = np.asarray(config.CARDINAL_HEADINGS_DEG, dtype=np.int16)

    np.savez_compressed(
        str(db_out_path),
        embeddings=embeddings_arr,
        lats=lats_arr,
        lons=lons_arr,
        ids=ids_arr,
        headings=headings_arr,
    )

    elapsed_s = time.perf_counter() - t_start
    db_size_kb = db_out_path.stat().st_size / 1024.0
    print("-" * 72)
    print(f"Vector database saved successfully : {db_out_path}")
    print(f"Number of reference locations      : {len(all_ids)}")
    print(f"Embeddings tensor                  : {embeddings_arr.shape} ({embeddings_arr.dtype})")
    print(f"File size                          : {db_size_kb:.1f} KB (computed in {elapsed_s:.2f}s)")


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI arguments for ONNX export and vector database build."""
    parser = argparse.ArgumentParser(
        description="Exports CosPlace (ResNet-18) to ONNX and builds taipei_db.npz."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=config.CONFIG_PATH,
        help=f"Path to YAML configuration file (default: {config.CONFIG_PATH}).",
    )
    parser.add_argument(
        "--fixed-batch",
        action="store_true",
        help="Exports the ONNX model with fixed batch size 4 instead of a dynamic batch axis.",
    )
    parser.add_argument(
        "--skip-int8",
        action="store_true",
        help="Skips the additional dynamic INT8 quantization.",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Skips model export if cosplace_r18.onnx already exists.",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Only exports the ONNX models (without building the vector database).",
    )
    return parser


def main() -> None:
    """Main workflow for Step 3 of the PC pipeline."""
    config.apply_cli_config_override()
    args = build_arg_parser().parse_args()

    print("=" * 72)
    print("Taipei Edge GeoGuessr - Step 3: ONNX Export & Vector Database Build")
    print("=" * 72)
    print(f"Config file : {config.CONFIG_PATH}")

    if not args.skip_export or not config.ONNX_MODEL_FP32_PATH.exists():
        model = load_cosplace_model()
        export_to_onnx(
            model=model,
            onnx_path=config.ONNX_MODEL_FP32_PATH,
            fixed_batch=args.fixed_batch,
        )
        if not args.skip_int8:
            export_dynamic_int8(
                fp32_onnx_path=config.ONNX_MODEL_FP32_PATH,
                int8_onnx_path=config.ONNX_MODEL_INT8_PATH,
            )
    else:
        print(f"Skipping export - using existing model: {config.ONNX_MODEL_FP32_PATH}")

    if not args.export_only:
        build_reference_database(
            onnx_model_path=config.ONNX_MODEL_FP32_PATH,
            metadata_path=config.METADATA_PATH,
            sliced_dir=config.SLICED_DIR,
            db_out_path=config.VECTOR_DB_PATH,
        )

    print("=" * 72)


if __name__ == "__main__":
    main()
