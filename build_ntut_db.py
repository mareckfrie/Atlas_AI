"""
Step 5 — Build Compact float16 NTUT Reference Database (`ntut_db.npz`) & Run
End-to-End 4-View Edge Verification (Strictly WITHOUT PyTorch).

Mirrors the Arduino UNO Q runtime environment (`onnxruntime`, `PIL`/`numpy` only):
  1. Encodes all 4-view (N=0, E=90, S=180, W=270) database locations into
     `edge_artifacts/ntut_db.npz` with keys:
       - `embeddings`: shape (N, 4, 512), dtype float16, L2-normalized
       - `lats`      : shape (N,), dtype float64
       - `lons`      : shape (N,), dtype float64
       - `ids`       : shape (N,), string array
  2. Evaluates both `eigenplaces_r101_fp32.onnx` and `eigenplaces_r101_int8.onnx`
     on the held-out 4-view `queries/` using cyclic 4-rotation matching, reporting
     Recall@1/3/5 (10m / 25m / 50m), Median & P90 meter error, and latency.

Usage:
  python build_ntut_db.py \
      --int8-model edge_artifacts/eigenplaces_r101_int8.onnx \
      --fp32-model edge_artifacts/eigenplaces_r101_fp32.onnx \
      --eval-dir work_data/eval_dataset \
      --out-db edge_artifacts/ntut_db.npz
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
HEADINGS = (0, 90, 180, 270)


def preprocess_pil(path: Path, size: int = 512) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if w != h:
        side = min(w, h)
        img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    return (np.transpose(rgb, (2, 0, 1)) - IMAGENET_MEAN) / IMAGENET_STD


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def group_4view_locations(folder: Path) -> list[dict[str, Any]]:
    by_id: dict[str, dict[int, Path]] = defaultdict(dict)
    coords: dict[str, tuple[float, float]] = {}

    for p in sorted(folder.glob("*.jpg")):
        parts = p.name.split("@")
        lat, lon = float(parts[5]), float(parts[6])
        lid = str(parts[7])
        yaw = int(parts[9]) % 360
        by_id[lid][yaw] = p
        coords[lid] = (lat, lon)

    locations: list[dict[str, Any]] = []
    for lid in sorted(by_id.keys()):
        views = by_id[lid]
        if all(h in views for h in HEADINGS):
            lat, lon = coords[lid]
            locations.append(
                {
                    "id": lid,
                    "lat": lat,
                    "lon": lon,
                    "paths": [views[h] for h in HEADINGS],
                }
            )
    return locations


def encode_locations_onnx(
    model_path: Path,
    locations: list[dict[str, Any]],
    size: int = 512,
    force_cpu: bool = False,
) -> tuple[np.ndarray, list[float]]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    providers = (
        ["CPUExecutionProvider"]
        if force_cpu or "CUDAExecutionProvider" not in ort.get_available_providers()
        else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
    input_name = sess.get_inputs()[0].name

    embeddings = np.empty((len(locations), 4, 512), dtype=np.float32)
    latencies_ms: list[float] = []

    for idx, loc in enumerate(locations):
        batch = np.stack([preprocess_pil(p, size=size) for p in loc["paths"]], axis=0).astype(np.float32)
        t0 = time.perf_counter()
        out = sess.run(None, {input_name: batch})[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)
        embeddings[idx] = out

    return embeddings, latencies_ms


def benchmark_4view_retrieval(
    db_emb_f16: np.ndarray,
    db_locs: list[dict[str, Any]],
    q_emb_f32: np.ndarray,
    q_locs: list[dict[str, Any]],
) -> dict[str, float]:
    db_f32 = db_emb_f16.astype(np.float32).reshape(len(db_locs), -1)  # (N_db, 2048)

    rot_scores = []
    for shift in range(4):
        q_rot = np.roll(q_emb_f32, shift=-shift, axis=1).reshape(len(q_locs), -1)
        rot_scores.append((q_rot @ db_f32.T) / 4.0)
    scores = np.max(np.stack(rot_scores, axis=0), axis=0)  # (N_q, N_db)
    top_k = np.argsort(-scores, axis=1)[:, :5]

    top1_errs: list[float] = []
    hits_r3_25 = 0
    hits_r5_25 = 0

    for qi, qloc in enumerate(q_locs):
        dists_top5 = [
            haversine_m(qloc["lat"], qloc["lon"], db_locs[di]["lat"], db_locs[di]["lon"])
            for di in top_k[qi]
        ]
        top1_errs.append(dists_top5[0])
        if any(d <= 25.0 for d in dists_top5[:3]):
            hits_r3_25 += 1
        if any(d <= 25.0 for d in dists_top5[:5]):
            hits_r5_25 += 1

    errs = np.array(top1_errs, dtype=np.float64)
    return {
        "R@1_10m": round(float(100.0 * np.mean(errs <= 10.0)), 2),
        "R@1_25m": round(float(100.0 * np.mean(errs <= 25.0)), 2),
        "R@1_50m": round(float(100.0 * np.mean(errs <= 50.0)), 2),
        "R@3_25m": round(float(100.0 * hits_r3_25 / max(1, len(q_locs))), 2),
        "R@5_25m": round(float(100.0 * hits_r5_25 / max(1, len(q_locs))), 2),
        "median_error_m": round(float(np.median(errs)), 2),
        "p90_error_m": round(float(np.percentile(errs, 90)), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 5: Build float16 ntut_db.npz & benchmark ONNX models")
    parser.add_argument("--int8-model", type=Path, default=Path("edge_artifacts/eigenplaces_r101_int8.onnx"))
    parser.add_argument("--fp32-model", type=Path, default=Path("edge_artifacts/eigenplaces_r101_fp32.onnx"))
    parser.add_argument("--eval-dir", type=Path, default=Path("work_data/eval_dataset"))
    parser.add_argument("--out-db", type=Path, default=Path("edge_artifacts/ntut_db.npz"))
    parser.add_argument("--input-size", type=int, default=512)
    args = parser.parse_args()

    db_locs = group_4view_locations(args.eval_dir / "database")
    q_locs = group_4view_locations(args.eval_dir / "queries")
    if not db_locs:
        raise RuntimeError(f"No 4-view database locations found in {args.eval_dir / 'database'}")

    print(f"[Step 5] Encoding {len(db_locs)} NTUT locations (4 views each) with {args.int8_model.name}...")
    db_emb_int8, _ = encode_locations_onnx(args.int8_model, db_locs, size=args.input_size, force_cpu=True)
    db_emb_f16 = db_emb_int8.astype(np.float16)

    args.out_db.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_db,
        embeddings=db_emb_f16,
        lats=np.array([loc["lat"] for loc in db_locs], dtype=np.float64),
        lons=np.array([loc["lon"] for loc in db_locs], dtype=np.float64),
        ids=np.array([loc["id"] for loc in db_locs]),
    )
    db_mb = args.out_db.stat().st_size / (1024 * 1024)

    summary: dict[str, Any] = {
        "db_path": str(args.out_db),
        "db_size_mb": round(db_mb, 2),
        "num_db_locations": len(db_locs),
        "num_query_locations": len(q_locs),
    }

    if q_locs:
        print(f"[Benchmark] Evaluating Static INT8 (CPU, 4 threads) on {len(q_locs)} held-out 4-view queries...")
        q_emb_int8, lat_int8 = encode_locations_onnx(
            args.int8_model, q_locs, size=args.input_size, force_cpu=True
        )
        m_int8 = benchmark_4view_retrieval(db_emb_f16, db_locs, q_emb_int8, q_locs)
        m_int8["p50_latency_4views_ms"] = round(float(np.median(lat_int8)), 1)
        m_int8["p99_latency_4views_ms"] = round(float(np.percentile(lat_int8, 99)), 1)
        summary["int8_qdq"] = m_int8

        if args.fp32_model.exists():
            print(f"[Benchmark] Evaluating FP32 ONNX (CPU, 4 threads) on {len(q_locs)} held-out 4-view queries...")
            db_emb_fp32, _ = encode_locations_onnx(args.fp32_model, db_locs, size=args.input_size, force_cpu=True)
            q_emb_fp32, lat_fp32 = encode_locations_onnx(
                args.fp32_model, q_locs, size=args.input_size, force_cpu=True
            )
            m_fp32 = benchmark_4view_retrieval(
                db_emb_fp32.astype(np.float16), db_locs, q_emb_fp32, q_locs
            )
            m_fp32["p50_latency_4views_ms"] = round(float(np.median(lat_fp32)), 1)
            m_fp32["p99_latency_4views_ms"] = round(float(np.percentile(lat_fp32, 99)), 1)
            summary["fp32"] = m_fp32

    report_path = args.out_db.parent / "benchmark_summary.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print("  STEP 5 COMPLETE — NTUT REFERENCE DB & 4-VIEW EDGE BENCHMARK")
    print("=" * 68)
    print(f"  Database Artifact : {args.out_db} ({db_mb:.2f} MB, {len(db_locs)} locations x 4 x 512 float16)")
    if "fp32" in summary:
        f = summary["fp32"]
        print(
            f"  ONNX FP32 (4-View): R@1(<10m)={f['R@1_10m']:.2f}% | R@1(<25m)={f['R@1_25m']:.2f}% | "
            f"Med={f['median_error_m']:.2f}m | P50={f['p50_latency_4views_ms']:.1f}ms"
        )
    if "int8_qdq" in summary:
        q = summary["int8_qdq"]
        print(
            f"  INT8 QDQ  (4-View): R@1(<10m)={q['R@1_10m']:.2f}% | R@1(<25m)={q['R@1_25m']:.2f}% | "
            f"Med={q['median_error_m']:.2f}m | P50={q['p50_latency_4views_ms']:.1f}ms"
        )
    print(f"  Handover for UNO Q: {args.int8_model} + {args.out_db}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
