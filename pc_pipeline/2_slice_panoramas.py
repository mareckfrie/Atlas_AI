"""
Schritt 2 (PC-Pipeline): Equirectangular-360°-Panoramen in 4 Perspektiv-Bilder umwandeln.

Funktionsweise:
- Liest `data/metadata.json` und die zugehörigen 360°-Panoramen aus `data/raw_panos/`.
- Projiziert jedes Kugelpanorama mathematisch exakt mittels Lochkameramodell (`numpy` + `cv2.remap`)
  in 4 unverzerrte Perspektiv-Ansichten (90° horizontales & vertikales FOV) für die wahren
  Himmelsrichtungen:
    *   0° (Nord)
    *  90° (Ost)
    * 180° (Süd)
    * 270° (West)
- Berücksichtigt dabei den Mapillary `compass_angle` (Ausrichtung der Panoramamitte relativ
  zu geographisch Nord im Uhrzeigersinn).
- Speichert die 4 Bilder pro Standort in `data/sliced/<pano_id>/000.jpg`, `090.jpg`, `180.jpg`, `270.jpg`.
  Dadurch kann jeder Unterordner später auch direkt per `locate.py --test-dir data/sliced/<pano_id>`
  getestet werden!

Aufrufbeispiel:
    python pc_pipeline/2_slice_panoramas.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

# Projekt-Hauptverzeichnis zum Modulpfad hinzufügen
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


def precompute_camera_rays(out_size: int, fov_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Erzeugt die normierten 3D-Sehstrahlen einer quadratischen Lochkamera im Kamerakoordinatensystem:
      +Z = Blickrichtung nach vorn (optische Achse)
      +X = nach rechts im Bild
      +Y = nach oben im Bild
    """
    fov_rad = math.radians(fov_deg)
    focal_length = (0.5 * out_size) / math.tan(0.5 * fov_rad)

    # Pixelmittelpunkte von -(out_size/2 - 0.5) bis +(out_size/2 - 0.5)
    coords = np.arange(out_size, dtype=np.float32) + 0.5 - (0.5 * out_size)
    xx, yy = np.meshgrid(coords, -coords)  # yy positiv am oberen Bildrand (y_px = 0)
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
    Projiziert einen Ausschnitt aus einem horizontal zyklisch gepaddeten Equirectangular-Panorama
    in ein unverzerrtes Perspektivbild mittels `cv2.remap`.

    Parameter:
        padded_pano : Equirectangular-Bild mit je 1 Pixel Wrap-Padding links & rechts (Form: H x (W+2) x 3).
        pano_w      : Originalbreite W des Panoramas.
        pano_h      : Originalhöhe H des Panoramas.
        base_rays   : Vorberechnete Einheitsstrahlen (rx, ry, rz) der Lochkamera.
        yaw_deg     : Relativer Gierwinkel im Panorama im Uhrzeigersinn (0° = Bildmitte, +90° = rechts).
        pitch_deg   : Optionaler Neigungswinkel nach oben/unten (Standard: 0° Horizont).
    """
    rx, ry, rz = base_rays

    # Optionaler Pitch (Rotation um die X-Achse: positiv = Blick nach oben)
    if abs(pitch_deg) > 1e-6:
        pitch_rad = math.radians(pitch_deg)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        ry_p = ry * cp + rz * sp
        rz_p = -ry * sp + rz * cp
        rx_p = rx
    else:
        rx_p, ry_p, rz_p = rx, ry, rz

    # Yaw-Rotation im Uhrzeigersinn um die vertikale Y-Achse (von +Z Richtung +X)
    yaw_rad = math.radians(yaw_deg)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    wx = rx_p * cy + rz_p * sy
    wy = ry_p
    wz = -rx_p * sy + rz_p * cy

    # Kugelkoordinaten: Azimut lon_rad in [-pi, +pi], Elevation lat_rad in [-pi/2, +pi/2]
    lon_rad = np.arctan2(wx, wz)
    lat_rad = np.arcsin(np.clip(wy, -1.0, 1.0))

    # Abbildung auf Equirectangular-Pixelkoordinaten:
    # Horizontal: lon_rad = 0 liegt in der Bildmitte (u = W/2 - 0.5)
    # Vertikal  : lat_rad = +pi/2 liegt am oberen Rand (v = 0), -pi/2 unten (v = H - 1)
    map_x = ((lon_rad / (2.0 * math.pi)) + 0.5) * pano_w - 0.5
    map_x = np.mod(map_x, float(pano_w)).astype(np.float32) + 1.0  # +1 wegen 1px Wrap-Padding links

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
    headings_deg: Tuple[int, ...] = config.CARDINAL_HEADINGS_DEG,
    pitch_deg: float = 0.0,
) -> Dict[int, np.ndarray]:
    """
    Schneidet für ein 360°-Panorama alle 4 Himmelsrichtungen (0°, 90°, 180°, 270°)
    als unverzerrte Perspektivbilder aus.

    Da die Mitte des Mapillary-Panoramas in Richtung `compass_angle_deg` (relativ zu Nord)
    zeigt, liegt die gewünschte Welt-Himmelsrichtung `target_heading` im Panorama beim
    relativen Winkel:
        yaw_deg = (target_heading - compass_angle_deg) mod 360°
    """
    pano_h, pano_w = pano_bgr.shape[:2]
    # 1-Pixel zyklisches Padding links/rechts sorgt für nahtlose bilineare Interpolation an der +-180°-Kante
    padded_pano = np.pad(pano_bgr, ((0, 0), (1, 1), (0, 0)), mode="wrap")

    crops: Dict[int, np.ndarray] = {}
    for target_heading in headings_deg:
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
    """Lädt die Panorama-Einträge aus `data/metadata.json`."""
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadatendatei nicht gefunden: {metadata_path}\n"
            "Bitte führe zuerst `python pc_pipeline/1_fetch_mapillary.py` aus."
        )
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return list(data.get("images", []))
    if isinstance(data, list):
        return data
    raise ValueError(f"Unerwartetes JSON-Format in {metadata_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI-Argumente für das Panorama-Slicing."""
    parser = argparse.ArgumentParser(
        description="Wandelt 360°-Panoramen in jeweils 4 unverzerrte 90°-FOV Perspektivbilder um."
    )
    parser.add_argument(
        "--out-size",
        type=int,
        default=config.SLICE_OUTPUT_SIZE,
        help=f"Kantenlänge der quadratischen Ausgabebilder in Pixeln (Standard: {config.SLICE_OUTPUT_SIZE}).",
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=config.PERSPECTIVE_FOV_DEG,
        help=f"Horizontales/vertikales Sichtfeld in Grad (Standard: {config.PERSPECTIVE_FOV_DEG}).",
    )
    parser.add_argument(
        "--pitch",
        type=float,
        default=0.0,
        help="Optionaler Kameraneigungswinkel in Grad (z. B. +5 für leichten Blick nach oben).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Vorhandene Perspektiv-Crops in data/sliced/ überschreiben.",
    )
    return parser


def main() -> None:
    """Hauptablauf zum Slicen aller heruntergeladenen 360°-Panoramen."""
    args = build_arg_parser().parse_args()
    records = load_metadata(config.METADATA_PATH)

    print("=" * 72)
    print("Taipei Edge GeoGuessr – Schritt 2: 360°-Panoramen in Perspektiven slicen")
    print("=" * 72)
    print(f"Anzahl Standorte in Metadaten : {len(records)}")
    print(f"Perspektiv-Parameter          : {args.out_size}x{args.out_size} px | FOV {args.fov}° | Pitch {args.pitch}°")
    print(f"Zielverzeichnis               : {config.SLICED_DIR}")
    print("-" * 72)

    if not records:
        print("[Hinweis] Keine Einträge in metadata.json vorhanden.")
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
            print(f"  [{idx}/{len(records)}] [Warnung] Rohbild fehlt: {pano_path}")
            continue

        loc_out_dir = config.SLICED_DIR / pano_id
        expected_files = [loc_out_dir / f"{h:03d}.jpg" for h in config.CARDINAL_HEADINGS_DEG]
        if not args.overwrite and all(p.exists() and p.stat().st_size > 0 for p in expected_files):
            skipped_count += 1
            continue

        # Robustes Laden auch bei Nicht-ASCII-Pfaden unter Windows via np.fromfile + cv2.imdecode
        raw_bytes = np.fromfile(str(pano_path), dtype=np.uint8)
        pano_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if pano_bgr is None:
            print(f"  [{idx}/{len(records)}] [Warnung] Konnte Bild nicht dekodieren: {pano_path}")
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
                f"  [{idx}/{len(records)}] Verarbeitet: {pano_id} "
                f"(Kompass {compass_angle:5.1f}° -> 000/090/180/270.jpg)"
            )

    elapsed_s = time.perf_counter() - t_start
    print("-" * 72)
    print(
        f"Fertig in {elapsed_s:.2f}s! Neu geslict: {processed_count} Standorte | "
        f"Bereits vorhanden: {skipped_count} Standorte."
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
