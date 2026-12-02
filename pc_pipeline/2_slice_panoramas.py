"""
Step 2 (PC Pipeline): Convert equirectangular 360° panoramas into 4 perspective images.

How it works:
- Reads `data/metadata.json` and the corresponding 360° panoramas from `data/raw_panos/`.
- Mathematically projects each spherical panorama using a pinhole camera model
  (`numpy` + `cv2.remap`) into 4 undistorted perspective views (90° horizontal &
  vertical FOV) for the true cardinal directions:
    *   0° (North)
    *  90° (East)
    * 180° (South)
    * 270° (West)
- Accounts for the Mapillary `compass_angle` (orientation of the panorama center
  clockwise relative to geographic North).
- Saves the 4 images per location in `data/sliced/<pano_id>/000.jpg`, `090.jpg`,
  `180.jpg`, `270.jpg`. This allows each subfolder to be tested directly later via
  `locate.py --test-dir data/sliced/<pano_id>`!

Usage example:
    python pc_pipeline/2_slice_panoramas.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Add project root to module path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


def precompute_camera_rays(out_size: int, fov_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates normalized 3D viewing rays of a square pinhole camera in camera coordinates:
      +Z = forward viewing direction (optical axis)
      +X = right in image
      +Y = up in image
    """
    fov_rad = math.radians(fov_deg)
    focal_length = (0.5 * out_size) / math.tan(0.5 * fov_rad)

    # Pixel centers from -(out_size/2 - 0.5) to +(out_size/2 - 0.5)
    coords = np.arange(out_size, dtype=np.float32) + 0.5 - (0.5 * out_size)
    xx, yy = np.meshgrid(coords, -coords)  # yy positive at top edge (y_px = 0)
    zz = np.full_like(xx, focal_length, dtype=np.float32)

    norm = np.sqrt(xx * xx + yy * yy + zz * zz)
    return xx / norm, yy / norm, zz / norm


def equirectangular_to_perspective(
    padded_pano: np.ndarray,
    pano_w: int,
    pano_h: int,
    base_rays: Tuple[np.ndarray, np.ndarray, np.ndarray],
    yaw_deg: float,
    pitch_deg: float = 0.0,
) -> np.ndarray:
    """
    Projects a crop from a horizontally wrap-padded equirectangular panorama
    into an undistorted perspective image using `cv2.remap`.

    Parameters:
        padded_pano : Equirectangular image with 1-pixel wrap padding on left & right (shape: H x (W+2) x 3).
        pano_w      : Original width W of the panorama.
        pano_h      : Original height H of the panorama.
        base_rays   : Precomputed unit rays (rx, ry, rz) of the pinhole camera.
        yaw_deg     : Relative clockwise yaw angle in the panorama (0° = center, +90° = right).
        pitch_deg   : Optional pitch angle up/down (default: 0° horizon).
    """
    rx, ry, rz = base_rays

    # Optional pitch (rotation around the X-axis: positive = looking up)
    if abs(pitch_deg) > 1e-6:
        pitch_rad = math.radians(pitch_deg)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        ry_p = ry * cp + rz * sp
        rz_p = -ry * sp + rz * cp
        rx_p = rx
    else:
        rx_p, ry_p, rz_p = rx, ry, rz

    # Clockwise yaw rotation around the vertical Y-axis (from +Z toward +X)
    yaw_rad = math.radians(yaw_deg)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    wx = rx_p * cy + rz_p * sy
    wy = ry_p
    wz = -rx_p * sy + rz_p * cy

    # Spherical coordinates: azimuth lon_rad in [-pi, +pi], elevation lat_rad in [-pi/2, +pi/2]
    lon_rad = np.arctan2(wx, wz)
    lat_rad = np.arcsin(np.clip(wy, -1.0, 1.0))

    # Map to equirectangular pixel coordinates:
    # Horizontal: lon_rad = 0 is at the image center (u = W/2 - 0.5)
    # Vertical  : lat_rad = +pi/2 is at the top edge (v = 0), -pi/2 at the bottom (v = H - 1)
    map_x = ((lon_rad / (2.0 * math.pi)) + 0.5) * pano_w - 0.5
    map_x = np.mod(map_x, float(pano_w)).astype(np.float32) + 1.0  # +1 for 1px left wrap padding

    map_y = (0.5 - (lat_rad / math.pi)) * pano_h - 0.5
    map_y = np.clip(map_y, 0.0, float(pano_h - 1)).astype(np.float32)

    return cv2.remap(
        padded_pano,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def slice_single_panorama(
    pano_bgr: np.ndarray,
    compass_angle_deg: float,
    base_rays: Tuple[np.ndarray, np.ndarray, np.ndarray],
    headings_deg: Optional[Tuple[int, ...]] = None,
    pitch_deg: float = 0.0,
) -> Dict[int, np.ndarray]:
    """
    Crops all 4 cardinal directions (0°, 90°, 180°, 270°) from a 360° panorama
    as undistorted perspective images.

    Since the center of the Mapillary panorama faces `compass_angle_deg` (relative to North),
    the desired world compass heading `target_heading` lies in the panorama at relative angle:
        yaw_deg = (target_heading - compass_angle_deg) mod 360°
    """
    headings = config.CARDINAL_HEADINGS_DEG if headings_deg is None else headings_deg
    pano_h, pano_w = pano_bgr.shape[:2]
    # 1-pixel cyclic padding left/right ensures seamless bilinear interpolation across the +-180° seam
    padded_pano = np.pad(pano_bgr, ((0, 0), (1, 1), (0, 0)), mode="wrap")

    crops: Dict[int, np.ndarray] = {}
    for target_heading in headings:
        relative_yaw = (float(target_heading) - float(compass_angle_deg)) % 360.0
        crops[target_heading] = equirectangular_to_perspective(
            padded_pano=padded_pano,
            pano_w=pano_w,
            pano_h=pano_h,
            base_rays=base_rays,
            yaw_deg=relative_yaw,
            pitch_deg=pitch_deg,
        )
    return crops


def load_metadata(metadata_path: Path) -> List[Dict[str, Any]]:
    """Loads panorama entries from `data/metadata.json`."""
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}\n"
            "Please run `python pc_pipeline/1_fetch_mapillary.py` first."
        )
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return list(data.get("images", []))
    if isinstance(data, list):
        return data
    raise ValueError(f"Unexpected JSON format in {metadata_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI arguments for panorama slicing."""
    parser = argparse.ArgumentParser(
        description="Converts 360° panoramas into 4 undistorted 90°-FOV perspective images each."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=config.CONFIG_PATH,
        help=f"Path to YAML configuration file (default: {config.CONFIG_PATH}).",
    )
    parser.add_argument(
        "--out-size",
        type=int,
        default=config.SLICE_OUTPUT_SIZE,
        help=f"Side length of square output images in pixels (default: {config.SLICE_OUTPUT_SIZE}).",
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=config.PERSPECTIVE_FOV_DEG,
        help=f"Horizontal/vertical field of view in degrees (default: {config.PERSPECTIVE_FOV_DEG}).",
    )
    parser.add_argument(
        "--pitch",
        type=float,
        default=0.0,
        help="Optional camera pitch angle in degrees (e.g. +5 for looking slightly upward).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing perspective crops in data/sliced/.",
    )
    return parser


def main() -> None:
    """Main workflow to slice all downloaded 360° panoramas."""
    config.apply_cli_config_override()
    args = build_arg_parser().parse_args()
    records = load_metadata(config.METADATA_PATH)

    print("=" * 72)
    print("Taipei Edge GeoGuessr - Step 2: Slice 360° Panoramas into Perspectives")
    print("=" * 72)
    print(f"Config file           : {config.CONFIG_PATH}")
    print(f"Locations in metadata : {len(records)}")
    print(f"Perspective params    : {args.out_size}x{args.out_size} px | FOV {args.fov}° | Pitch {args.pitch}°")
    print(f"Target directory      : {config.SLICED_DIR}")
    print("-" * 72)

    if not records:
        print("[Info] No entries present in metadata.json.")
        return

    config.SLICED_DIR.mkdir(parents=True, exist_ok=True)
    base_rays = precompute_camera_rays(out_size=args.out_size, fov_deg=args.fov)

    t_start = time.perf_counter()
    processed_count = 0
    skipped_count = 0

    for idx, rec in enumerate(records, start=1):
        pano_id = str(rec["id"])
        compass_angle = float(rec.get("compass_angle", 0.0))

        rel_path = rec.get("file_path")
        pano_path = (PROJECT_ROOT / rel_path) if rel_path else (config.RAW_PANOS_DIR / f"{pano_id}.jpg")

        if not pano_path.exists():
            print(f"  [{idx}/{len(records)}] [Warning] Raw image missing: {pano_path}")
            continue

        loc_out_dir = config.SLICED_DIR / pano_id
        expected_files = [loc_out_dir / f"{h:03d}.jpg" for h in config.CARDINAL_HEADINGS_DEG]
        if not args.overwrite and all(p.exists() and p.stat().st_size > 0 for p in expected_files):
            skipped_count += 1
            continue

        # Robust loading even with non-ASCII paths on Windows via np.fromfile + cv2.imdecode
        raw_bytes = np.fromfile(str(pano_path), dtype=np.uint8)
        pano_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if pano_bgr is None:
            print(f"  [{idx}/{len(records)}] [Warning] Could not decode image: {pano_path}")
            continue

        crops = slice_single_panorama(
            pano_bgr=pano_bgr,
            compass_angle_deg=compass_angle,
            base_rays=base_rays,
            headings_deg=config.CARDINAL_HEADINGS_DEG,
            pitch_deg=args.pitch,
        )

        loc_out_dir.mkdir(parents=True, exist_ok=True)
        for heading, crop_bgr in crops.items():
            out_file = loc_out_dir / f"{heading:03d}.jpg"
            ok, encoded = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if ok:
                encoded.tofile(str(out_file))

        processed_count += 1
        if processed_count % 10 == 0 or idx == len(records):
            print(
                f"  [{idx}/{len(records)}] Processed: {pano_id} "
                f"(Compass {compass_angle:5.1f}° -> 000/090/180/270.jpg)"
            )

    elapsed_s = time.perf_counter() - t_start
    print("-" * 72)
    print(
        f"Done in {elapsed_s:.2f}s! Newly sliced: {processed_count} locations | "
        f"Already present: {skipped_count} locations."
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
