"""
Step 1 (PC Pipeline): Fetch 360° panoramas via the Mapillary Graph API v4.

Features:
- Fetches all 360° panoramas (`is_pano=true`) for a configurable bounding box in
  Taipei, including `id`, `computed_geometry` (Lat/Lon), `compass_angle`, and `thumb_1024_url`.
- Automatically splits larger areas (e.g. all of Taipei via `--full-taipei`) into
  small bounding box tiles (< 0.01 sq degrees API limit).
- Optional spatial filtering (`--min-distance-m`) to thin out extremely dense
  consecutive captures from the same camera run.
- Saves panorama images under `data/raw_panos/<id>.jpg` and structured metadata
  in `data/metadata.json`.

Usage examples:
    python pc_pipeline/1_fetch_mapillary.py
    python pc_pipeline/1_fetch_mapillary.py --bbox 121.530,25.040,121.538,25.046 --max-images 50
    python pc_pipeline/1_fetch_mapillary.py --full-taipei --min-distance-m 15
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

# Add project root to module path so `import config` always works
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

BBox = Tuple[float, float, float, float]


def parse_bbox(bbox_str: str) -> BBox:
    """Parses a string 'min_lon,min_lat,max_lon,max_lat' into a validated float tuple."""
    parts = [p.strip() for p in bbox_str.split(",")]
    if len(parts) != 4:
        raise ValueError(
            f"Invalid bounding box format '{bbox_str}'. "
            "Expected: 'min_lon,min_lat,max_lon,max_lat'."
        )
    min_lon, min_lat, max_lon, max_lat = map(float, parts)
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError(
            f"Invalid bounding box bounds: min must be less than max ({bbox_str})."
        )
    if not (-180.0 <= min_lon <= 180.0 and -180.0 <= max_lon <= 180.0):
        raise ValueError("Longitudes must be between -180 and +180.")
    if not (-90.0 <= min_lat <= 90.0 and -90.0 <= max_lat <= 90.0):
        raise ValueError("Latitudes must be between -90 and +90.")
    return (min_lon, min_lat, max_lon, max_lat)


def split_bbox_into_tiles(
    bbox: BBox,
    max_area_sq_deg: Optional[float] = None,
) -> List[BBox]:
    """
    Automatically splits an arbitrarily large bounding box into uniform tiles
    so each tile is guaranteed to be smaller than `max_area_sq_deg` (< 0.01 sq deg).
    """
    if max_area_sq_deg is None:
        max_area_sq_deg = config.MAX_TILE_AREA_SQ_DEG
    if max_area_sq_deg <= 0.0 or max_area_sq_deg >= 0.01:
        raise ValueError(
            f"max_area_sq_deg ({max_area_sq_deg}) must be between 0 and < 0.01 sq degrees."
        )

    min_lon, min_lat, max_lon, max_lat = bbox
    dlon = max_lon - min_lon
    dlat = max_lat - min_lat
    total_area = dlon * dlat

    if total_area <= max_area_sq_deg:
        return [bbox]

    # Maximum side length with a small safety margin against floating-point rounding
    max_side = math.sqrt(max_area_sq_deg) * 0.98
    nx = max(1, math.ceil(dlon / max_side))
    ny = max(1, math.ceil(dlat / max_side))

    step_lon = dlon / nx
    step_lat = dlat / ny

    tiles: List[BBox] = []
    for iy in range(ny):
        t_min_lat = min_lat + iy * step_lat
        t_max_lat = max_lat if iy == ny - 1 else (min_lat + (iy + 1) * step_lat)
        for ix in range(nx):
            t_min_lon = min_lon + ix * step_lon
            t_max_lon = max_lon if ix == nx - 1 else (min_lon + (ix + 1) * step_lon)
            tiles.append(
                (
                    round(t_min_lon, 7),
                    round(t_min_lat, 7),
                    round(t_max_lon, 7),
                    round(t_max_lat, 7),
                )
            )
    return tiles


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes the great-circle distance between two GPS points in meters (Haversine formula)."""
    earth_radius_m = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * earth_radius_m * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def load_access_token(cli_token: Optional[str] = None) -> str:
    """Loads the Mapillary Access Token from CLI argument or `.env` / environment variable."""
    load_dotenv(PROJECT_ROOT / ".env")
    token = (cli_token or os.getenv("MAPILLARY_ACCESS_TOKEN", "")).strip()
    if not token or "YOUR_TOKEN_HERE" in token or "DEIN_TOKEN_HIER" in token:
        raise RuntimeError(
            "No valid MAPILLARY_ACCESS_TOKEN found!\n"
            "Please copy '.env.example' to '.env' and enter your Mapillary token "
            "(or pass it via `--token MLY|...`)."
        )
    return token


def request_with_retries(
    session: requests.Session,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    max_retries: int = 3,
    timeout: float = 30.0,
) -> requests.Response:
    """Executes an HTTP GET request with exponential backoff on rate limits / network errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                wait_s = 2.0**attempt
                print(
                    f"  [Warning] HTTP {resp.status_code} - retrying in {wait_s:.0f}s "
                    f"({attempt}/{max_retries})..."
                )
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries:
                wait_s = 2.0**attempt
                print(
                    f"  [Warning] Network error ({exc}) - retrying in {wait_s:.0f}s "
                    f"({attempt}/{max_retries})..."
                )
                time.sleep(wait_s)
            else:
                raise
    raise RuntimeError(f"HTTP request failed: {last_exc}")


def fetch_panos_in_tile(
    session: requests.Session,
    token: str,
    tile: BBox,
) -> List[Dict[str, Any]]:
    """Fetches all 360° panorama metadata within a single tile."""
    min_lon, min_lat, max_lon, max_lat = tile
    headers = {"Authorization": f"OAuth {token}"}
    params: Optional[Dict[str, Any]] = {
        "bbox": f"{min_lon:.6f},{min_lat:.6f},{max_lon:.6f},{max_lat:.6f}",
        "is_pano": "true",
        "fields": (
            "id,computed_geometry,geometry,"
            "compass_angle,computed_compass_angle,"
            "thumb_1024_url,captured_at"
        ),
        "limit": config.MAPILLARY_PAGE_LIMIT,
    }

    url: Optional[str] = config.MAPILLARY_API_IMAGES_URL
    collected: List[Dict[str, Any]] = []

    while url:
        resp = request_with_retries(session, url, params=params, headers=headers)
        payload = resp.json()
        items = payload.get("data", [])

        for item in items:
            image_id = str(item.get("id", "")).strip()
            thumb_url = item.get("thumb_1024_url")
            # Prefer SfM-corrected geometry (`computed_geometry`), fall back to EXIF (`geometry`)
            geom = item.get("computed_geometry") or item.get("geometry")
            # Prefer SfM-corrected compass angle if available, otherwise `compass_angle`
            compass = item.get("computed_compass_angle")
            if compass is None:
                compass = item.get("compass_angle")

            if not image_id or not thumb_url or not geom or compass is None:
                continue

            coords = geom.get("coordinates")
            if not isinstance(coords, list) or len(coords) < 2:
                continue

            # NOTE: GeoJSON coordinates are in [Longitude, Latitude] order!
            lon = float(coords[0])
            lat = float(coords[1])

            # Safety check that the point actually lies inside the tile
            if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                continue

            collected.append(
                {
                    "id": image_id,
                    "lat": lat,
                    "lon": lon,
                    "compass_angle": float(compass) % 360.0,
                    "raw_compass_angle": item.get("compass_angle"),
                    "computed_compass_angle": item.get("computed_compass_angle"),
                    "has_computed_geometry": item.get("computed_geometry") is not None,
                    "thumb_1024_url": thumb_url,
                    "captured_at": item.get("captured_at"),
                }
            )

        # Pagination: follow `paging.next` if more results exist in this tile
        next_url = payload.get("paging", {}).get("next")
        url = next_url
        params = None  # `next_url` already contains all query parameters

    return collected


def filter_by_minimum_distance(
    records: List[Dict[str, Any]],
    min_distance_m: float,
) -> List[Dict[str, Any]]:
    """
    Keeps only locations that are at least `min_distance_m` meters apart.
    Ideal when scaling to all of Taipei to avoid redundant burst frames at traffic lights.
    """
    if min_distance_m <= 0.0:
        return records

    kept: List[Dict[str, Any]] = []
    # Prefer entries with SfM-computed geometry first
    sorted_records = sorted(
        records,
        key=lambda r: (not r.get("has_computed_geometry", False), r["id"]),
    )
    for cand in sorted_records:
        too_close = any(
            haversine_distance_m(cand["lat"], cand["lon"], ref["lat"], ref["lon"])
            < min_distance_m
            for ref in kept
        )
        if not too_close:
            kept.append(cand)
    return kept


def download_panoramas(
    session: requests.Session,
    records: List[Dict[str, Any]],
    output_dir: Path,
    overwrite: bool = False,
) -> List[Dict[str, Any]]:
    """Downloads the panorama JPEGs and adds the relative file path to the metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_records: List[Dict[str, Any]] = []
    total = len(records)

    for idx, rec in enumerate(records, start=1):
        img_id = rec["id"]
        target_path = output_dir / f"{img_id}.jpg"

        if target_path.exists() and target_path.stat().st_size > 0 and not overwrite:
            rec["file_path"] = str(target_path.relative_to(PROJECT_ROOT).as_posix())
            valid_records.append(rec)
            print(f"  [{idx}/{total}] Skipping (already exists): {img_id}.jpg")
            continue

        try:
            resp = request_with_retries(session, rec["thumb_1024_url"], timeout=45.0)
            content = resp.content
            if len(content) < 512:
                print(f"  [{idx}/{total}] [Warning] File too small, skipping {img_id}")
                continue

            # Atomic write via temporary file prevents corrupted JPEGs on interruption
            tmp_path = output_dir / f"{img_id}.jpg.part"
            tmp_path.write_bytes(content)
            tmp_path.replace(target_path)

            rec["file_path"] = str(target_path.relative_to(PROJECT_ROOT).as_posix())
            valid_records.append(rec)
            print(
                f"  [{idx}/{total}] Downloaded: {img_id}.jpg "
                f"({rec['lat']:.6f}, {rec['lon']:.6f} | Compass: {rec['compass_angle']:.1f}°)"
            )
        except Exception as exc:
            print(f"  [{idx}/{total}] [Error] Download failed for {img_id}: {exc}")

    return valid_records


def build_arg_parser() -> argparse.ArgumentParser:
    """Creates the CLI argument parser for the Mapillary download script."""
    parser = argparse.ArgumentParser(
        description="Downloads 360° panoramas from Taipei via the Mapillary Graph API v4."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=config.CONFIG_PATH,
        help=f"Path to YAML configuration file (default: {config.CONFIG_PATH}).",
    )
    parser.add_argument(
        "--bbox",
        type=str,
        default=config.DEFAULT_BBOX_STR,
        help=(
            "Bounding box as 'min_lon,min_lat,max_lon,max_lat' "
            f"(default: {config.DEFAULT_BBOX_STR})."
        ),
    )
    parser.add_argument(
        "--full-taipei",
        action="store_true",
        help=(
            "Uses the large bounding box for all of Taipei "
            f"{config.TAIPEI_FULL_BBOX} and automatically splits it into tiles."
        ),
    )
    parser.add_argument(
        "--max-tile-area",
        type=float,
        default=config.MAX_TILE_AREA_SQ_DEG,
        help=(
            "Maximum tile area in square degrees (< 0.01 for Mapillary v4, "
            f"default: {config.MAX_TILE_AREA_SQ_DEG})."
        ),
    )
    parser.add_argument(
        "--min-distance-m",
        type=float,
        default=0.0,
        help="Minimum distance between two panoramas in meters (e.g. 10.0 for large areas).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional upper limit on the total number of panoramas to download.",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Mapillary Access Token (overrides MAPILLARY_ACCESS_TOKEN from .env).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download already existing panorama files.",
    )
    return parser


def main() -> None:
    """Main workflow to fetch, filter, and save Mapillary 360° panoramas."""
    config.apply_cli_config_override()
    args = build_arg_parser().parse_args()
    token = load_access_token(args.token)

    bbox = config.TAIPEI_FULL_BBOX if args.full_taipei else parse_bbox(args.bbox)
    tiles = split_bbox_into_tiles(bbox, max_area_sq_deg=args.max_tile_area)

    print("=" * 72)
    print("Taipei Edge GeoGuessr - Step 1: Fetch Mapillary 360° Panoramas")
    print("=" * 72)
    print(f"Config File         : {config.CONFIG_PATH}")
    print(f"Target Bounding Box : {bbox}")
    print(f"Number of Tiles     : {len(tiles)} (max. {args.max_tile_area} sq deg/tile)")
    if args.min_distance_m > 0:
        print(f"Spatial Filter      : min. {args.min_distance_m:.1f} m spacing")
    print("-" * 72)

    all_by_id: Dict[str, Dict[str, Any]] = {}
    with requests.Session() as session:
        for tile_idx, tile in enumerate(tiles, start=1):
            print(
                f"[Tile {tile_idx}/{len(tiles)}] Querying API for "
                f"({tile[0]:.5f}, {tile[1]:.5f}) -> ({tile[2]:.5f}, {tile[3]:.5f}) ..."
            )
            tile_records = fetch_panos_in_tile(session, token, tile)
            for rec in tile_records:
                all_by_id[rec["id"]] = rec
            print(
                f"  -> {len(tile_records)} panoramas found in tile "
                f"(Total unique: {len(all_by_id)})"
            )

        unique_records = sorted(all_by_id.values(), key=lambda r: r["id"])
        if not unique_records:
            print(
                "\n[Info] No 360° panoramas found in this bounding box. "
                "Check coordinates or expand the search area."
            )
            return

        if args.min_distance_m > 0.0:
            before_count = len(unique_records)
            unique_records = filter_by_minimum_distance(unique_records, args.min_distance_m)
            print(
                f"\nDistance filter ({args.min_distance_m:.1f} m): "
                f"{before_count} -> {len(unique_records)} locations kept."
            )

        if args.max_images is not None and args.max_images > 0:
            unique_records = unique_records[: args.max_images]
            print(f"Limiting selection to at most {len(unique_records)} panoramas.")

        print(f"\nStarting image download to '{config.RAW_PANOS_DIR}' ...")
        downloaded = download_panoramas(
            session=session,
            records=unique_records,
            output_dir=config.RAW_PANOS_DIR,
            overwrite=args.overwrite,
        )

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    metadata_payload = {
        "bbox": list(bbox),
        "num_tiles": len(tiles),
        "min_distance_m": args.min_distance_m,
        "count": len(downloaded),
        "images": downloaded,
    }
    config.METADATA_PATH.write_text(
        json.dumps(metadata_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("-" * 72)
    print(f"Done! {len(downloaded)} panoramas saved in: {config.RAW_PANOS_DIR}")
    print(f"Metadata saved in                    : {config.METADATA_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
