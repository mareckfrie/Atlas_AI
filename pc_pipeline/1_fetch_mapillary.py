"""
Schritt 1 (PC-Pipeline): 360°-Panoramen über die Mapillary Graph API v4 laden.

Funktionen:
- Lädt für eine konfigurierbare Bounding-Box in Taipeh alle 360°-Panoramen (`is_pano=true`)
  inklusive `id`, `computed_geometry` (Lat/Lon), `compass_angle` und `thumb_1024_url`.
- Teilt größere Gebiete (z. B. ganz Taipeh via `--full-taipei`) automatisch in kleine
  Bounding-Box-Kacheln (< 0.01 Quadratgrad API-Limit) auf.
- Optionales räumliches Filtern (`--min-distance-m`), um extrem dicht aufeinanderfolgende
  Aufnahmen derselben Kamerafahrt auszudünnen.
- Speichert die Panoramabilder unter `data/raw_panos/<id>.jpg` und die zugehörigen
  Metadaten strukturiert in `data/metadata.json`.

Aufrufbeispiel:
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

# Projekt-Hauptverzeichnis zum Modulpfad hinzufügen, damit `import config` immer klappt
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

BBox = Tuple[float, float, float, float]


def parse_bbox(bbox_str: str) -> BBox:
    """Parst einen String 'min_lon,min_lat,max_lon,max_lat' in ein validiertes Float-Tupel."""
    parts = [p.strip() for p in bbox_str.split(",")]
    if len(parts) != 4:
        raise ValueError(
            f"Ungültiges Bounding-Box-Format '{bbox_str}'. "
            "Erwartet: 'min_lon,min_lat,max_lon,max_lat'."
        )
    min_lon, min_lat, max_lon, max_lat = map(float, parts)
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError(
            f"Ungültige Bounding-Box-Grenzen: min muss kleiner als max sein ({bbox_str})."
        )
    if not (-180.0 <= min_lon <= 180.0 and -180.0 <= max_lon <= 180.0):
        raise ValueError("Längengrade (Longitude) müssen zwischen -180 und +180 liegen.")
    if not (-90.0 <= min_lat <= 90.0 and -90.0 <= max_lat <= 90.0):
        raise ValueError("Breitengrade (Latitude) müssen zwischen -90 und +90 liegen.")
    return (min_lon, min_lat, max_lon, max_lat)


def split_bbox_into_tiles(
    bbox: BBox,
    max_area_sq_deg: float = config.MAX_TILE_AREA_SQ_DEG,
) -> List[BBox]:
    """
    Teilt eine beliebig große Bounding-Box automatisch in gleichmäßige Kacheln auf,
    sodass jede Kachel garantiert kleiner als `max_area_sq_deg` (< 0.01 Quadratgrad) ist.
    """
    if max_area_sq_deg <= 0.0 or max_area_sq_deg >= 0.01:
        raise ValueError(
            f"max_area_sq_deg ({max_area_sq_deg}) muss zwischen 0 und < 0.01 Quadratgrad liegen."
        )

    min_lon, min_lat, max_lon, max_lat = bbox
    dlon = max_lon - min_lon
    dlat = max_lat - min_lat
    total_area = dlon * dlat

    if total_area <= max_area_sq_deg:
        return [bbox]

    # Maximale Kantenlänge mit kleinem Sicherheitspuffer gegen Gleitkomma-Rundung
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
    """Berechnet die Großkreisdistanz zweier GPS-Punkte in Metern (Haversine-Formel)."""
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
    """Lädt den Mapillary Access Token aus CLI-Argument oder `.env` / Umgebungsvariable."""
    load_dotenv(PROJECT_ROOT / ".env")
    token = (cli_token or os.getenv("MAPILLARY_ACCESS_TOKEN", "")).strip()
    if not token or "DEIN_TOKEN_HIER" in token:
        raise RuntimeError(
            "Kein gültiger MAPILLARY_ACCESS_TOKEN gefunden!\n"
            "Bitte kopiere '.env.example' zu '.env' und trage deinen Mapillary-Token ein "
            "(oder übergib ihn per `--token MLY|...`)."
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
    """Führt einen HTTP-GET-Request mit exponentiellem Backoff bei Rate-Limits/Netzwerkfehlern aus."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                wait_s = 2.0**attempt
                print(
                    f"  [Warnung] HTTP {resp.status_code} – erneuter Versuch in {wait_s:.0f}s "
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
                    f"  [Warnung] Netzwerkfehler ({exc}) – erneuter Versuch in {wait_s:.0f}s "
                    f"({attempt}/{max_retries})..."
                )
                time.sleep(wait_s)
            else:
                raise
    raise RuntimeError(f"HTTP-Anfrage fehlgeschlagen: {last_exc}")


def fetch_panos_in_tile(
    session: requests.Session,
    token: str,
    tile: BBox,
) -> List[Dict[str, Any]]:
    """Ruft alle 360°-Panorama-Metadaten innerhalb einer einzelnen Kachel ab."""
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
            # Bevorzuge SfM-korrigierte Geometrie (`computed_geometry`), Fallback auf EXIF (`geometry`)
            geom = item.get("computed_geometry") or item.get("geometry")
            # Bevorzuge SfM-korrigierten Kompasswinkel, falls vorhanden, sonst `compass_angle`
            compass = item.get("computed_compass_angle")
            if compass is None:
                compass = item.get("compass_angle")

            if not image_id or not thumb_url or not geom or compass is None:
                continue

            coords = geom.get("coordinates")
            if not isinstance(coords, list) or len(coords) < 2:
                continue

            # ACHTUNG: GeoJSON-Koordinaten sind im Format [Longitude, Latitude]!
            lon = float(coords[0])
            lat = float(coords[1])

            # Sicherheitscheck, dass der Punkt wirklich innerhalb der Kachel liegt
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

        # Pagination: Folge `paging.next`, falls weitere Ergebnisse in dieser Kachel existieren
        next_url = payload.get("paging", {}).get("next")
        url = next_url
        params = None  # `next_url` enthält bereits alle Query-Parameter

    return collected


def filter_by_minimum_distance(
    records: List[Dict[str, Any]],
    min_distance_m: float,
) -> List[Dict[str, Any]]:
    """
    Behält nur Standorte bei, die mindestens `min_distance_m` Meter voneinander entfernt sind.
    Ideal beim Skalieren auf ganz Taipeh, um redundante Serienbilder an Ampeln zu vermeiden.
    """
    if min_distance_m <= 0.0:
        return records

    kept: List[Dict[str, Any]] = []
    # Bevorzuge Einträge mit SfM-berechneter Geometrie zuerst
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
    """Lädt die Panorama-JPEGs herunter und ergänzt den relativen Dateipfad in den Metadaten."""
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_records: List[Dict[str, Any]] = []
    total = len(records)

    for idx, rec in enumerate(records, start=1):
        img_id = rec["id"]
        target_path = output_dir / f"{img_id}.jpg"

        if target_path.exists() and target_path.stat().st_size > 0 and not overwrite:
            rec["file_path"] = str(target_path.relative_to(PROJECT_ROOT).as_posix())
            valid_records.append(rec)
            print(f"  [{idx}/{total}] Überspringe (bereits vorhanden): {img_id}.jpg")
            continue

        try:
            resp = request_with_retries(session, rec["thumb_1024_url"], timeout=45.0)
            content = resp.content
            if len(content) < 512:
                print(f"  [{idx}/{total}] [Warnung] Datei zu klein, überspringe {img_id}")
                continue

            # Atomares Schreiben über temporäre Datei verhindert defekte JPEGs bei Abbruch
            tmp_path = output_dir / f"{img_id}.jpg.part"
            tmp_path.write_bytes(content)
            tmp_path.replace(target_path)

            rec["file_path"] = str(target_path.relative_to(PROJECT_ROOT).as_posix())
            valid_records.append(rec)
            print(
                f"  [{idx}/{total}] Heruntergeladen: {img_id}.jpg "
                f"({rec['lat']:.6f}, {rec['lon']:.6f} | Kompass: {rec['compass_angle']:.1f}°)"
            )
        except Exception as exc:
            print(f"  [{idx}/{total}] [Fehler] Download für {img_id} fehlgeschlagen: {exc}")

    return valid_records


def build_arg_parser() -> argparse.ArgumentParser:
    """Erstellt den CLI-Argument-Parser für das Mapillary-Download-Skript."""
    parser = argparse.ArgumentParser(
        description="Lädt 360°-Panoramen aus Taipeh über die Mapillary Graph API v4 herunter."
    )
    parser.add_argument(
        "--bbox",
        type=str,
        default=config.DEFAULT_BBOX_STR,
        help=(
            "Bounding-Box als 'min_lon,min_lat,max_lon,max_lat' "
            f"(Standard: {config.DEFAULT_BBOX_STR})."
        ),
    )
    parser.add_argument(
        "--full-taipei",
        action="store_true",
        help=(
            "Nutzt die große Bounding-Box für ganz Taipeh "
            f"{config.TAIPEI_FULL_BBOX} und teilt sie automatisch in Kacheln auf."
        ),
    )
    parser.add_argument(
        "--max-tile-area",
        type=float,
        default=config.MAX_TILE_AREA_SQ_DEG,
        help=(
            "Maximale Kachelfläche in Quadratgrad (< 0.01 für Mapillary v4, "
            f"Standard: {config.MAX_TILE_AREA_SQ_DEG})."
        ),
    )
    parser.add_argument(
        "--min-distance-m",
        type=float,
        default=0.0,
        help="Mindestabstand zwischen zwei Panoramen in Metern (z. B. 10.0 für große Gebiete).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optionale Obergrenze für die Gesamtzahl herunterzuladender Panoramen.",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Mapillary Access Token (überschreibt MAPILLARY_ACCESS_TOKEN aus .env).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Bereits existierende Panorama-Dateien erneut herunterladen.",
    )
    return parser


def main() -> None:
    """Hauptablauf zum Abrufen, Filtern und Speichern der Mapillary-360°-Panoramen."""
    args = build_arg_parser().parse_args()
    token = load_access_token(args.token)

    bbox = config.TAIPEI_FULL_BBOX if args.full_taipei else parse_bbox(args.bbox)
    tiles = split_bbox_into_tiles(bbox, max_area_sq_deg=args.max_tile_area)

    print("=" * 72)
    print("Taipei Edge GeoGuessr – Schritt 1: Mapillary 360°-Panoramen abrufen")
    print("=" * 72)
    print(f"Ziel-Bounding-Box : {bbox}")
    print(f"Anzahl Kacheln    : {len(tiles)} (max. {args.max_tile_area} Quadratgrad/Kachel)")
    if args.min_distance_m > 0:
        print(f"Räumlicher Filter : mind. {args.min_distance_m:.1f} m Abstand")
    print("-" * 72)

    all_by_id: Dict[str, Dict[str, Any]] = {}
    with requests.Session() as session:
        for tile_idx, tile in enumerate(tiles, start=1):
            print(
                f"[Kachel {tile_idx}/{len(tiles)}] Frage API ab für "
                f"({tile[0]:.5f}, {tile[1]:.5f}) -> ({tile[2]:.5f}, {tile[3]:.5f}) ..."
            )
            tile_records = fetch_panos_in_tile(session, token, tile)
            for rec in tile_records:
                all_by_id[rec["id"]] = rec
            print(
                f"  -> {len(tile_records)} Panoramen in Kachel gefunden "
                f"(Gesamt eindeutig: {len(all_by_id)})"
            )

        unique_records = sorted(all_by_id.values(), key=lambda r: r["id"])
        if not unique_records:
            print(
                "\n[Hinweis] Keine 360°-Panoramen in dieser Bounding-Box gefunden. "
                "Prüfe Koordinaten oder vergrößere den Suchbereich."
            )
            return

        if args.min_distance_m > 0.0:
            before_count = len(unique_records)
            unique_records = filter_by_minimum_distance(unique_records, args.min_distance_m)
            print(
                f"\nDistanzfilter ({args.min_distance_m:.1f} m): "
                f"{before_count} -> {len(unique_records)} Standorte behalten."
            )

        if args.max_images is not None and args.max_images > 0:
            unique_records = unique_records[: args.max_images]
            print(f"Begrenze Auswahl auf maximal {len(unique_records)} Panoramen.")

        print(f"\nStarte Bild-Download nach '{config.RAW_PANOS_DIR}' ...")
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
    print(f"Fertig! {len(downloaded)} Panoramen gespeichert in: {config.RAW_PANOS_DIR}")
    print(f"Metadaten gespeichert in                 : {config.METADATA_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
