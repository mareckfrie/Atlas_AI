"""
Download Mapillary 360-degree panoramas around NTUT Campus (Taipei)
and format them into the EigenPlaces directory structure:

    root_datafolder/
      ├── images_root.txt
      ├── path_images_paths.txt
      └── path/
            └── @<utm_e>@<utm_n>@51@R@<lat>@<lon>@<id>@@<yaw>@@@@.jpg

Each panorama is resized to 3328x512 (PANO_WIDTH = int(512 * 6.5)) to match
datasets/eigenplaces_dataset.py.

Usage:
    python download_ntut_dataset.py --min-distance-m 10 --max-panos 300
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# NTUT Campus bounding box (~1.0 km x 1.1 km)
NTUT_MIN_LAT = 25.0380
NTUT_MAX_LAT = 25.0475
NTUT_MIN_LON = 121.5295
NTUT_MAX_LON = 121.5410

# Expected by datasets/eigenplaces_dataset.py
EIGENPLACES_PANO_WIDTH = int(512 * 6.5)  # 3328
EIGENPLACES_PANO_HEIGHT = 512

MAPILLARY_API_URL = "https://graph.mapillary.com/images"
MAPILLARY_FIELDS = (
    "id,geometry,computed_geometry,compass_angle,computed_compass_angle,"
    "is_pano,sequence,captured_at,thumb_2048_url"
)


def load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def latlon_to_utm(lat: float, lon: float) -> tuple[float, float, int, str]:
    """Convert WGS84 (lat, lon) to UTM (easting, northing, zone_number, band)."""
    try:
        import utm as utm_pkg  # type: ignore

        e, n, zn, zl = utm_pkg.from_latlon(lat, lon)
        return float(e), float(n), int(zn), str(zl)
    except ImportError:
        pass

    a = 6378137.0
    e2 = 0.00669437999014
    e_prime2 = e2 / (1.0 - e2)
    k0 = 0.9996

    zone_number = int((lon + 180.0) / 6.0) + 1
    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    lon_origin = math.radians((zone_number - 1) * 6 - 180 + 3)

    n_val = a / math.sqrt(1.0 - e2 * math.sin(lat_rad) ** 2)
    t_val = math.tan(lat_rad) ** 2
    c_val = e_prime2 * math.cos(lat_rad) ** 2
    a_val = math.cos(lat_rad) * (lon_rad - lon_origin)

    m_val = a * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * lat_rad
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * math.sin(2 * lat_rad)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * math.sin(4 * lat_rad)
        - (35 * e2**3 / 3072) * math.sin(6 * lat_rad)
    )

    easting = (
        k0
        * n_val
        * (
            a_val
            + (1 - t_val + c_val) * a_val**3 / 6
            + (5 - 18 * t_val + t_val**2 + 72 * c_val - 58 * e_prime2) * a_val**5 / 120
        )
        + 500000.0
    )
    northing = k0 * (
        m_val
        + n_val
        * math.tan(lat_rad)
        * (
            a_val**2 / 2
            + (5 - t_val + 9 * c_val + 4 * c_val**2) * a_val**4 / 24
            + (61 - 58 * t_val + t_val**2 + 600 * c_val - 330 * e_prime2) * a_val**6 / 720
        )
    )
    if lat < 0:
        northing += 10000000.0

    bands = "CDEFGHJKLMNPQRSTUVWX"
    band_idx = max(0, min(len(bands) - 1, int((lat + 80.0) / 8.0)))
    return easting, northing, zone_number, bands[band_idx]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def tile_bbox(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    max_area: float = 0.000015,
) -> list[tuple[float, float, float, float]]:
    width = max_lon - min_lon
    height = max_lat - min_lat
    area = width * height
    if area <= max_area:
        return [(min_lon, min_lat, max_lon, max_lat)]

    n_splits = math.ceil(math.sqrt(area / max_area))
    d_lon = width / n_splits
    d_lat = height / n_splits
    return [
        (
            min_lon + i * d_lon,
            min_lat + j * d_lat,
            min_lon + (i + 1) * d_lon,
            min_lat + (j + 1) * d_lat,
        )
        for i in range(n_splits)
        for j in range(n_splits)
    ]


def fetch_json(url: str, token: str, retries: int = 2) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"OAuth {token}",
            "User-Agent": "AtlasAI-DatasetBuilder/1.0",
        },
    )
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            if "Checked 15000 images" in body or attempt == retries:
                raise RuntimeError(f"Mapillary HTTP {exc.code}: {body}") from exc
            time.sleep(1.0 * attempt)
        except urllib.error.URLError as exc:
            if attempt == retries:
                raise RuntimeError(f"Network error contacting Mapillary: {exc}") from exc
            time.sleep(1.0 * attempt)
    return {}


def parse_record(item: dict[str, Any]) -> dict[str, Any] | None:
    geom = item.get("computed_geometry") or item.get("geometry")
    if not geom or "coordinates" not in geom:
        return None
    lon, lat = float(geom["coordinates"][0]), float(geom["coordinates"][1])
    compass = item.get("computed_compass_angle")
    if compass is None:
        compass = item.get("compass_angle")
    if compass is None:
        return None
    url = item.get("thumb_2048_url")
    if not url:
        return None

    utm_e, utm_n, zone_num, zone_band = latlon_to_utm(lat, lon)
    return {
        "id": str(item["id"]),
        "lat": lat,
        "lon": lon,
        "utm_e": utm_e,
        "utm_n": utm_n,
        "utm_zone": zone_num,
        "utm_band": zone_band,
        "yaw": int(round(float(compass))) % 360,
        "thumb_2048_url": url,
    }


def fetch_tile_panos(
    tile: tuple[float, float, float, float], token: str
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    pending = [tile]
    while pending:
        t_min_lon, t_min_lat, t_max_lon, t_max_lat = pending.pop(0)
        params = urllib.parse.urlencode(
            {
                "fields": MAPILLARY_FIELDS,
                "bbox": f"{t_min_lon:.6f},{t_min_lat:.6f},{t_max_lon:.6f},{t_max_lat:.6f}",
                "is_pano": "true",
                "limit": 100,
            }
        )
        next_url: str | None = f"{MAPILLARY_API_URL}?{params}"
        try:
            while next_url:
                payload = fetch_json(next_url, token, retries=2)
                for item in payload.get("data", []):
                    rec = parse_record(item)
                    if rec is not None:
                        results.append(rec)
                next_url = payload.get("paging", {}).get("next")
        except RuntimeError as exc:
            if "Checked 15000 images" in str(exc) and (t_max_lon - t_min_lon) > 0.0008:
                mid_lon = (t_min_lon + t_max_lon) / 2.0
                mid_lat = (t_min_lat + t_max_lat) / 2.0
                pending.extend(
                    [
                        (t_min_lon, t_min_lat, mid_lon, mid_lat),
                        (mid_lon, t_min_lat, t_max_lon, mid_lat),
                        (t_min_lon, mid_lat, mid_lon, t_max_lat),
                        (mid_lon, mid_lat, t_max_lon, t_max_lat),
                    ]
                )
    return results


def fetch_ntut_panos(token: str) -> list[dict[str, Any]]:
    tiles = tile_bbox(NTUT_MIN_LON, NTUT_MIN_LAT, NTUT_MAX_LON, NTUT_MAX_LAT)
    print(f"[Mapillary] Querying {len(tiles)} tiles around NTUT Campus...", flush=True)
    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch_tile_panos, t, token) for t in tiles]
        for fut in as_completed(futures):
            for rec in fut.result():
                if rec["id"] not in seen:
                    seen.add(rec["id"])
                    records.append(rec)
    print(f"[Mapillary] Found {len(records)} unique 360-degree panoramas.", flush=True)
    return records


def deduplicate_spatial(records: list[dict[str, Any]], min_dist_m: float) -> list[dict[str, Any]]:
    if min_dist_m <= 0:
        return list(records)
    kept: list[dict[str, Any]] = []
    cell_size = max(min_dist_m, 1.0)
    grid: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        gx = int(rec["utm_e"] // cell_size)
        gy = int(rec["utm_n"] // cell_size)
        too_close = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in grid.get((gx + dx, gy + dy), ()):
                    if haversine_m(rec["lat"], rec["lon"], other["lat"], other["lon"]) < min_dist_m:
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


def make_eigenplaces_filename(rec: dict[str, Any]) -> str:
    return (
        f"@{rec['utm_e']:.2f}@{rec['utm_n']:.2f}@{rec['utm_zone']}@{rec['utm_band']}"
        f"@{rec['lat']:.6f}@{rec['lon']:.6f}@{rec['id']}@@{rec['yaw']}@@@@.jpg"
    )


def download_single_pano(
    rec: dict[str, Any], out_dir: Path, resize_for_eigenplaces: bool
) -> str | None:
    filename = make_eigenplaces_filename(rec)
    out_path = out_dir / filename
    if out_path.exists() and out_path.stat().st_size > 0:
        return filename

    try:
        with urllib.request.urlopen(rec["thumb_2048_url"], timeout=30) as resp:
            raw_bytes = resp.read()
    except Exception:
        return None

    if resize_for_eigenplaces:
        try:
            from PIL import Image  # type: ignore

            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            img = img.resize(
                (EIGENPLACES_PANO_WIDTH, EIGENPLACES_PANO_HEIGHT),
                Image.Resampling.BILINEAR,
            )
            img.save(out_path, format="JPEG", quality=90)
            return filename
        except ImportError:
            pass

    out_path.write_bytes(raw_bytes)
    return filename


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build root_datafolder with NTUT Mapillary panoramas and images_root.txt"
    )
    parser.add_argument("--root-dir", type=Path, default=Path("root_datafolder"))
    parser.add_argument("--min-distance-m", type=float, default=15.0)
    parser.add_argument("--max-panos", type=int, default=200)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--no-resize",
        action="store_true",
        help="Save raw Mapillary 2048px panoramas instead of resizing to 3328x512",
    )
    args = parser.parse_args()

    load_env_file(Path(".env"))
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        print("ERROR: MAPILLARY_TOKEN missing in .env or environment.", file=sys.stderr)
        return 1

    records = fetch_ntut_panos(token)
    selected = deduplicate_spatial(records, args.min_distance_m)
    if args.max_panos and args.max_panos > 0:
        selected = selected[: args.max_panos]

    root_dir: Path = args.root_dir
    images_dir = root_dir / "path"
    images_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Download] Saving {len(selected)} panoramas into {images_dir} "
        f"(resize_3328x512={not args.no_resize})...",
        flush=True,
    )

    saved_filenames: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(download_single_pano, rec, images_dir, not args.no_resize)
            for rec in selected
        ]
        for idx, fut in enumerate(as_completed(futures), 1):
            fname = fut.result()
            if fname is not None:
                saved_filenames.append(fname)
            if idx % 50 == 0 or idx == len(selected):
                print(f"  Progress: {idx}/{len(selected)} (saved: {len(saved_filenames)})", flush=True)

    saved_filenames.sort()

    # 1. root_datafolder/images_root.txt (relative paths from root_datafolder)
    images_root_txt = root_dir / "images_root.txt"
    images_root_txt.write_text(
        "\n".join(f"path/{name}" for name in saved_filenames) + "\n",
        encoding="utf-8",
    )

    # 2. root_datafolder/path_images_paths.txt (auto-discovered by datasets/dataset_utils.py)
    eigenplaces_index_txt = root_dir / "path_images_paths.txt"
    eigenplaces_index_txt.write_text(
        "\n".join(saved_filenames) + "\n",
        encoding="utf-8",
    )

    print(
        f"\n[Done] Created {root_dir}/ with {len(saved_filenames)} images.\n"
        f"  - {images_root_txt}\n"
        f"  - {eigenplaces_index_txt}\n"
        f"  - {images_dir}/ ({len(saved_filenames)} .jpg files)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
