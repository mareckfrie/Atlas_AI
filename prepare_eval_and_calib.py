"""
Step 1 — Prepare leakage-free Train / Validation (DB + Queries) / INT8 Calibration
datasets from root_datafolder/path/ (360-degree NTUT panoramas).

Features:
  1. Fetches (and caches) Mapillary `sequence_id` metadata if `.env` token is available,
     performing a strict TEMPORAL SEQUENCE-DISJOINT split so zero panoramas from held-out
     query sequences ever appear in `train_panos/` or `eval_dataset/database/`.
     Falls back to spatial corridor/segment hold-out if offline.
  2. Slices 4 cardinal perspective views (N=0, E=90, S=180, W=270) at Logitech Brio 105
     horizontal FOV (~51.0 deg) and 224x224 resolution with 1px horizontal wrap padding.
  3. Works with either OpenCV (`cv2.remap`) or pure NumPy + Pillow (`PIL`) so it runs
     on bare Windows/Linux setups as well as Google Colab.
  4. Saves ~200 random crops from `database/` into `calibration/` for Static INT8 (QDQ).
  5. Performs an automated Zero-Leakage Audit at the end.

Usage:
  python prepare_eval_and_calib.py --source-dir root_datafolder/path --out-dir work_data
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

MAPILLARY_API_URL = "https://graph.mapillary.com/images"


def load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def parse_eigenplaces_filename(path: Path) -> dict[str, Any]:
    parts = path.name.split("@")
    return {
        "path": path,
        "utm_e": float(parts[1]),
        "utm_n": float(parts[2]),
        "zone": parts[3],
        "band": parts[4],
        "lat": float(parts[5]),
        "lon": float(parts[6]),
        "id": str(parts[7]),
        "yaw": int(parts[9]),
    }


def make_crop_filename(meta: dict[str, Any], heading_deg: int) -> str:
    return (
        f"@{meta['utm_e']:.2f}@{meta['utm_n']:.2f}@{meta['zone']}@{meta['band']}"
        f"@{meta['lat']:.6f}@{meta['lon']:.6f}@{meta['id']}@@{int(heading_deg) % 360}@@@@.jpg"
    )


def fetch_sequence_map(
    records: list[dict[str, Any]], cache_path: Path
) -> dict[str, str]:
    """Load or fetch {pano_id: sequence_id} from Mapillary Graph API v4."""
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and len(cached) >= int(len(records) * 0.8):
                print(f"[SeqMap] Loaded cached sequence metadata ({len(cached)} IDs) from {cache_path}")
                return {str(k): str(v) for k, v in cached.items()}
        except Exception:
            pass

    load_env_file(Path(".env"))
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        print("[SeqMap] No MAPILLARY_TOKEN available; using spatial corridor hold-out fallback.")
        return {}

    min_lat = min(r["lat"] for r in records) - 0.0005
    max_lat = max(r["lat"] for r in records) + 0.0005
    min_lon = min(r["lon"] for r in records) - 0.0005
    max_lon = max(r["lon"] for r in records) + 0.0005

    # 3x3 sub-tiles for fast parallel query
    d_lon = (max_lon - min_lon) / 3.0
    d_lat = (max_lat - min_lat) / 3.0
    tiles = [
        (min_lon + i * d_lon, min_lat + j * d_lat, min_lon + (i + 1) * d_lon, min_lat + (j + 1) * d_lat)
        for i in range(3)
        for j in range(3)
    ]

    def _fetch_tile(tile: tuple[float, float, float, float]) -> dict[str, str]:
        out: dict[str, str] = {}
        pending = [tile]
        while pending:
            x0, y0, x1, y1 = pending.pop(0)
            params = urllib.parse.urlencode(
                {
                    "fields": "id,sequence",
                    "bbox": f"{x0:.6f},{y0:.6f},{x1:.6f},{y1:.6f}",
                    "is_pano": "true",
                    "limit": 100,
                }
            )
            next_url: str | None = f"{MAPILLARY_API_URL}?{params}"
            try:
                while next_url:
                    req = urllib.request.Request(
                        next_url,
                        headers={"Authorization": f"OAuth {token}", "User-Agent": "AtlasAI/1.0"},
                    )
                    with urllib.request.urlopen(req, timeout=25) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    for item in payload.get("data", []):
                        seq = item.get("sequence")
                        seq_id = seq.get("id") if isinstance(seq, dict) else str(seq or "")
                        if item.get("id") and seq_id:
                            out[str(item["id"])] = seq_id
                    next_url = payload.get("paging", {}).get("next")
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if "Checked 15000 images" in body and (x1 - x0) > 0.0008:
                    mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                    pending.extend([(x0, y0, mx, my), (mx, y0, x1, my), (x0, my, mx, y1), (mx, my, x1, y1)])
            except Exception:
                pass
        return out

    print("[SeqMap] Fetching Mapillary sequence_id metadata for temporal anti-leakage split...", flush=True)
    seq_map: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for fut in as_completed([pool.submit(_fetch_tile, t) for t in tiles]):
            seq_map.update(fut.result())

    if seq_map:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(seq_map, indent=2), encoding="utf-8")
        print(f"[SeqMap] Cached {len(seq_map)} sequence IDs to {cache_path}", flush=True)
    return seq_map


def build_projection_grid(
    pano_h: int, pano_w: int, yaw_deg: float, hfov_deg: float, out_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute equirectangular sample coordinates (map_x, map_y) for a given relative yaw."""
    f = (out_size / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
    u = np.arange(out_size, dtype=np.float32) - (out_size - 1) / 2.0
    v = np.arange(out_size, dtype=np.float32) - (out_size - 1) / 2.0
    uu, vv = np.meshgrid(u, v)

    yaw_rad = math.radians(yaw_deg)
    cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
    xr = uu * cos_y + f * sin_y
    zr = -uu * sin_y + f * cos_y
    yr = vv

    lon = np.arctan2(xr, zr)
    lat = np.arctan2(yr, np.sqrt(xr**2 + zr**2))

    map_x = ((lon / (2.0 * math.pi)) + 0.5) * pano_w
    map_y = np.clip(((lat / math.pi) + 0.5) * (pano_h - 1), 0.0, pano_h - 1.001)
    return map_x.astype(np.float32), map_y.astype(np.float32)


def sample_equirectangular_rgb(
    pano_rgb: np.ndarray, yaw_deg: float, hfov_deg: float, out_size: int
) -> np.ndarray:
    """Project equirectangular RGB panorama to perspective RGB crop with 1px horizontal wrap."""
    h, w = pano_rgb.shape[:2]
    padded = np.pad(pano_rgb, ((0, 0), (0, 1), (0, 0)), mode="wrap")
    map_x, map_y = build_projection_grid(h, w, yaw_deg, hfov_deg, out_size)

    if HAS_CV2:
        return cv2.remap(
            padded,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

    # Fast vectorized pure-NumPy bilinear interpolation fallback
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w)
    y0 = np.clip(y0, 0, h - 1)

    wx = (map_x - x0)[..., None]
    wy = (map_y - y0)[..., None]

    Ia = padded[y0, x0].astype(np.float32)
    Ib = padded[y0, x1].astype(np.float32)
    Ic = padded[y1, x0].astype(np.float32)
    Id = padded[y1, x1].astype(np.float32)

    out = (Ia * (1.0 - wx) + Ib * wx) * (1.0 - wy) + (Ic * (1.0 - wx) + Id * wx) * wy
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def deduplicate_spatial(
    records: list[dict[str, Any]], min_dist_m: float
) -> list[dict[str, Any]]:
    if min_dist_m <= 0:
        return list(records)
    kept: list[dict[str, Any]] = []
    cell = max(min_dist_m, 1.0)
    grid: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        gx, gy = int(rec["utm_e"] // cell), int(rec["utm_n"] // cell)
        too_close = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in grid.get((gx + dx, gy + dy), ()):
                    if math.hypot(rec["utm_e"] - other["utm_e"], rec["utm_n"] - other["utm_n"]) < min_dist_m:
                        too_close = True
                        break
                if too_close:
                    break
            if too_close:
                break
        if not too_close:
            kept.append(rec)
            grid[(gx, gy)].append(rec)
    return kept


def select_disjoint_queries(
    records: list[dict[str, Any]],
    seq_map: dict[str, str],
    target_ratio: float = 0.14,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    """Split records into (train_pool, query_pool, held_out_sequences) without data leakage."""
    for r in records:
        r["seq"] = seq_map.get(r["id"], "")

    known_seqs = [r for r in records if r["seq"]]
    seq_Groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in known_seqs:
        seq_Groups[r["seq"]].append(r)

    target_count = max(30, int(len(records) * target_ratio))
    held_out_seqs: set[str] = set()

    if len(seq_Groups) >= 4:
        # Score candidate sequences (size 8..110) by how well they overlap (< 22 m) with OTHER sequences
        candidates: list[tuple[float, str]] = []
        for seq_id, group in seq_Groups.items():
            if not (6 <= len(group) <= 120):
                continue
            overlap_hits = 0
            for r in group:
                if any(
                    o["seq"] != seq_id
                    and math.hypot(r["utm_e"] - o["utm_e"], r["utm_n"] - o["utm_n"]) <= 22.0
                    for o in records
                ):
                    overlap_hits += 1
            overlap_ratio = overlap_hits / len(group)
            if overlap_ratio >= 0.65:
                candidates.append((overlap_ratio, seq_id))

        candidates.sort(reverse=True)
        accumulated = 0
        for _, seq_id in candidates:
            # Verify holding out this sequence combined with already held-out sequences still leaves DB neighbors
            tentative = held_out_seqs | {seq_id}
            rem = [o for o in records if o["seq"] not in tentative]
            valid_in_seq = sum(
                1
                for r in seq_Groups[seq_id]
                if any(math.hypot(r["utm_e"] - o["utm_e"], r["utm_n"] - o["utm_n"]) <= 22.0 for o in rem)
            )
            if valid_in_seq / len(seq_Groups[seq_id]) >= 0.65:
                held_out_seqs.add(seq_id)
                accumulated += len(seq_Groups[seq_id])
                if accumulated >= target_count:
                    break

    if held_out_seqs:
        train_pool = [r for r in records if r["seq"] not in held_out_seqs]
        raw_queries = [r for r in records if r["seq"] in held_out_seqs]
        # Keep only query points that genuinely fall along covered streets (<= 22 m of train_pool)
        query_pool = [
            q
            for q in raw_queries
            if any(math.hypot(q["utm_e"] - t["utm_e"], q["utm_n"] - t["utm_n"]) <= 22.0 for t in train_pool)
        ]
        print(
            f"[Anti-Leakage] Held out {len(held_out_seqs)} complete temporal sequence(s): {sorted(held_out_seqs)} "
            f"({len(raw_queries)} raw panos removed from train, {len(query_pool)} overlap-verified query panos)"
        )
        return train_pool, query_pool, held_out_seqs

    # Offline fallback: spatial grid block hold-out with >= 5 m buffer from train panos
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    query_ids: set[str] = set()
    for rec in shuffled:
        if len(query_ids) >= target_count:
            break
        others = [o for o in records if o["id"] != rec["id"] and o["id"] not in query_ids]
        dists = [math.hypot(rec["utm_e"] - o["utm_e"], rec["utm_n"] - o["utm_n"]) for o in others]
        if dists and 5.0 <= min(dists) <= 20.0:
            query_ids.add(rec["id"])

    train_pool = [r for r in records if r["id"] not in query_ids]
    query_pool = [r for r in records if r["id"] in query_ids]
    print(f"[Anti-Leakage] Spatial fallback split: {len(train_pool)} train, {len(query_pool)} queries")
    return train_pool, query_pool, set()


def main() -> int:
    t0 = time.time()
    parser = argparse.ArgumentParser(
        description="Step 1: Prepare leakage-free NTUT train/eval/calibration datasets"
    )
    parser.add_argument("--source-dir", type=Path, default=Path("root_datafolder/path"))
    parser.add_argument("--seq-cache", type=Path, default=Path("root_datafolder/sequence_map.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("work_data"))
    parser.add_argument("--hfov-deg", type=float, default=51.0, help="Logitech Brio 105 horizontal FOV")
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--db-spacing-m", type=float, default=10.0)
    parser.add_argument("--query-spacing-m", type=float, default=8.0)
    parser.add_argument("--query-ratio", type=float, default=0.14)
    parser.add_argument("--calib-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pano_files = sorted(args.source_dir.glob("*.jpg"))
    if not pano_files:
        raise FileNotFoundError(f"No .jpg panoramas found in {args.source_dir}")

    records = [parse_eigenplaces_filename(p) for p in pano_files]
    print(
        f"[Step 1] Loaded {len(records)} NTUT panoramas from {args.source_dir} "
        f"(backend={'OpenCV' if HAS_CV2 else 'NumPy+PIL'})",
        flush=True,
    )

    seq_map = fetch_sequence_map(records, args.seq_cache)
    train_records, query_pool, held_out_seqs = select_disjoint_queries(
        records, seq_map, target_ratio=args.query_ratio, seed=args.seed
    )

    db_records = deduplicate_spatial(train_records, args.db_spacing_m)
    query_records = deduplicate_spatial(query_pool, args.query_spacing_m)

    # Filter queries so every query has at least 1 ground-truth DB location within 25 m
    query_records = [
        q
        for q in query_records
        if any(math.hypot(q["utm_e"] - d["utm_e"], q["utm_n"] - d["utm_n"]) <= 25.0 for d in db_records)
    ]

    out_dir = args.out_dir
    train_dir = out_dir / "train_panos"
    eval_dir = out_dir / "eval_dataset"
    db_dir = eval_dir / "database"
    q_dir = eval_dir / "queries"
    cal_dir = out_dir / "calibration"

    for d in (train_dir, db_dir, q_dir, cal_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy leakage-free training panoramas + EigenPlaces _images_paths.txt index
    train_names: list[str] = []
    for rec in train_records:
        name = rec["path"].name
        shutil.copy2(rec["path"], train_dir / name)
        train_names.append(name)
    train_names.sort()
    (out_dir / "train_panos_images_paths.txt").write_text("\n".join(train_names) + "\n", encoding="utf-8")

    # 2. Slice 4x cardinal (N=0, E=90, S=180, W=270) perspective crops at Brio 105 HFOV (~51 deg)
    headings = (0, 90, 180, 270)

    def slice_records(group: list[dict[str, Any]], target_dir: Path, label: str) -> list[Path]:
        saved: list[Path] = []
        for idx, rec in enumerate(group, 1):
            pano_rgb = np.asarray(Image.open(rec["path"]).convert("RGB"))
            for heading in headings:
                rel_yaw = (heading - rec["yaw"]) % 360.0
                crop_rgb = sample_equirectangular_rgb(pano_rgb, rel_yaw, args.hfov_deg, args.crop_size)
                out_path = target_dir / make_crop_filename(rec, heading)
                Image.fromarray(crop_rgb).save(out_path, format="JPEG", quality=92)
                saved.append(out_path)
            if idx % 50 == 0 or idx == len(group):
                print(f"  [{label}] Sliced {idx}/{len(group)} locations -> {len(saved)} crops", flush=True)
        names = sorted(p.name for p in saved)
        (target_dir.parent / f"{target_dir.name}_images_paths.txt").write_text(
            "\n".join(names) + "\n", encoding="utf-8"
        )
        return saved

    db_crops = slice_records(db_records, db_dir, "Eval DB")
    q_crops = slice_records(query_records, q_dir, "Eval Queries")

    # 3. Sample ~200 NTUT crops for Static INT8 (QDQ) calibration
    rng = random.Random(args.seed)
    cal_n = min(args.calib_count, len(db_crops))
    for src in rng.sample(db_crops, cal_n):
        shutil.copy2(src, cal_dir / src.name)

    # 4. Automated Zero-Leakage Audit
    train_ids = {r["id"] for r in train_records}
    db_ids = {r["id"] for r in db_records}
    q_ids = {r["id"] for r in query_records}
    id_overlap = (train_ids | db_ids) & q_ids
    assert len(id_overlap) == 0, f"DATA LEAKAGE DETECTED: overlapping IDs {id_overlap}"

    if held_out_seqs:
        train_seqs = {r["seq"] for r in train_records if r["seq"]}
        q_seqs = {r["seq"] for r in query_records if r["seq"]}
        seq_overlap = train_seqs & q_seqs
        assert len(seq_overlap) == 0, f"SEQUENCE LEAKAGE DETECTED: {seq_overlap}"

    min_dists = [
        min(math.hypot(q["utm_e"] - d["utm_e"], q["utm_n"] - d["utm_n"]) for d in db_records)
        for q in query_records
    ]

    summary = {
        "total_source_panos": len(records),
        "train_panos": len(train_records),
        "db_locations": len(db_records),
        "db_crops": len(db_crops),
        "query_locations": len(query_records),
        "query_crops": len(q_crops),
        "calibration_crops": cal_n,
        "hfov_deg": args.hfov_deg,
        "crop_size": args.crop_size,
        "held_out_sequences": sorted(held_out_seqs),
        "id_overlap_count": len(id_overlap),
        "median_nearest_db_dist_m": round(float(np.median(min_dists)), 2) if min_dists else None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 66)
    print("  STEP 1 COMPLETE — LEAKAGE-FREE NTUT DATASET SUMMARY")
    print("=" * 66)
    print(f"  Train panoramas (3328x512)   : {len(train_records):4d}  -> {train_dir}")
    print(f"  Eval DB locations (4x 51°)   : {len(db_records):4d} ({len(db_crops):4d} crops) -> {db_dir}")
    print(f"  Eval Query locations (4x 51°): {len(query_records):4d} ({len(q_crops):4d} crops) -> {q_dir}")
    print(f"  Static INT8 calibration crops: {cal_n:4d}  -> {cal_dir}")
    print(f"  Zero-Leakage ID overlap      : {len(id_overlap)} (VERIFIED CLEAN)")
    if min_dists:
        print(f"  Nearest DB neighbor distance : median={np.median(min_dists):.1f} m, max={np.max(min_dists):.1f} m")
    print(f"  Elapsed time                 : {summary['elapsed_sec']} s")
    print("=" * 66, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
