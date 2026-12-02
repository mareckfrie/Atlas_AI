"""
Taipei Edge GeoGuessr – Live-Lokalisierung auf dem Edge-Device (`edge_app/locate.py`).

Zielplattform:
    Qualcomm Arduino UNO Q (Debian Linux, 4 GB RAM, 32 GB Flash, USB-HD-Kamera)
    sowie Windows-PC für lokale Entwicklung & Tests.

STRIKTE ARCHITEKTUR-VORGABE:
    Dieses Skript nutzt KEIN PyTorch / Torchvision, sondern ausschließlich:
    - `onnxruntime`
    - `opencv-python` (`cv2`)
    - `numpy`
    - Python-Standardbibliothek

Modi:
    1. `--camera` (Standard):
       Öffnet die USB-Kamera und lässt den Nutzer per Leertaste oder Enter nacheinander
       4 Fotos im 90°-Winkel im Uhrzeigersinn aufnehmen (0°, 90°, 180°, 270° relativ zur
       beliebigen Startrichtung). Unterstützt automatisch auch Headless-SSH ohne Monitor!
    2. `--test-dir <pfad>`:
       Lädt 4 Testbilder aus einem Ordner (z. B. `data/sliced/<pano_id>`).

Aufrufbeispiele:
    python edge_app/locate.py --camera
    python edge_app/locate.py --test-dir data/sliced/<pano_id>
    python edge_app/locate.py --test-dir data/sliced/<pano_id> --int8
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

# ============================================================================
# Pfad- & Konfigurations-Setup (funktioniert sowohl mit config.py im Root als
# auch komplett eigenständig, wenn nur `edge_app/` auf den UNO Q kopiert wird!)
# ============================================================================
EDGE_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = EDGE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import config as _cfg  # type: ignore

    IMAGE_SIZE: Tuple[int, int] = _cfg.IMAGE_SIZE
    EMBEDDING_DIM: int = _cfg.EMBEDDING_DIM
    IMAGENET_MEAN: Tuple[float, float, float] = _cfg.IMAGENET_MEAN
    IMAGENET_STD: Tuple[float, float, float] = _cfg.IMAGENET_STD
    DEFAULT_CAM_INDEX: int = _cfg.DEFAULT_CAMERA_INDEX
    DEFAULT_CAM_WIDTH: int = _cfg.DEFAULT_CAMERA_WIDTH
    DEFAULT_CAM_HEIGHT: int = _cfg.DEFAULT_CAMERA_HEIGHT
    DEFAULT_TOP_K: int = _cfg.TOP_K_RESULTS
except ImportError:
    IMAGE_SIZE = (224, 224)
    EMBEDDING_DIM = 512
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    DEFAULT_CAM_INDEX = 0
    DEFAULT_CAM_WIDTH = 1280
    DEFAULT_CAM_HEIGHT = 720
    DEFAULT_TOP_K = 3

# Lokale Pfade relativ zu `edge_app/`, damit der Ordner 1:1 portabel bleibt
DEFAULT_MODEL_FP32: Path = EDGE_DIR / "models" / "cosplace_r18.onnx"
DEFAULT_MODEL_INT8: Path = EDGE_DIR / "models" / "cosplace_r18_int8.onnx"
DEFAULT_DB_PATH: Path = EDGE_DIR / "data" / "taipei_db.npz"

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Alle 4 zyklischen Permutationen der Query-Embeddings (q0, q1, q2, q3) gegen
# die Datenbank-Richtungen (Nord=0°, Ost=90°, Süd=180°, West=270°) sowie die
# daraus abgeleitete tatsächliche Himmelsrichtung des 1. Nutzerfotos:
CYCLIC_ROTATIONS: Tuple[Tuple[Tuple[int, int, int, int], str], ...] = (
    ((0, 1, 2, 3), "Nord (0°)"),
    ((1, 2, 3, 0), "West (270°)"),
    ((2, 3, 0, 1), "Süd (180°)"),
    ((3, 0, 1, 2), "Ost (90°)"),
)


def read_image_bgr(path: Path) -> np.ndarray:
    """Liest ein Bild zuverlässig (auch bei Unicode-/Sonderzeichenpfaden) im BGR-Format."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Bilddatei konnte nicht gelesen werden: {path}")
    return img


def load_images_from_directory(test_dir: Path) -> Tuple[List[np.ndarray], List[str]]:
    """Lädt die ersten 4 sortierten Bilder aus einem Testverzeichnis."""
    if not test_dir.exists() or not test_dir.is_dir():
        raise FileNotFoundError(f"Testverzeichnis existiert nicht: {test_dir}")

    candidates = sorted(
        [
            p
            for p in test_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
        ],
        key=lambda p: p.name.lower(),
    )
    if len(candidates) < 4:
        raise ValueError(
            f"Im Ordner '{test_dir}' wurden nur {len(candidates)} Bilder gefunden – "
            "es werden genau 4 Ansichten (0°, 90°, 180°, 270°) benötigt."
        )

    selected = candidates[:4]
    images = [read_image_bgr(p) for p in selected]
    names = [p.name for p in selected]
    return images, names


def has_gui_display() -> bool:
    """Prüft unter Linux (z. B. SSH auf Arduino UNO Q), ob eine grafische Anzeige aktiv ist."""
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def open_usb_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    """Öffnet die USB-Kamera plattformübergreifend (V4L2 auf Debian Linux, Standard auf Windows)."""
    if sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            f"USB-Kamera mit Index {camera_index} konnte nicht geöffnet werden! "
            "Prüfe die USB-Verbindung (unter Linux z. B. `ls /dev/video*`)."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    return cap


def draw_preview_hud(frame: np.ndarray, step_idx: int, rel_angle: int) -> np.ndarray:
    """Zeichnet einen quadratischen 1:1-Zielrahmen und Bedienhinweise in das Kameravorschaubild."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    side = min(h, w)
    x0 = (w - side) // 2
    y0 = (h - side) // 2

    # Quadratischer Center-Crop-Rahmen (entspricht exakt dem Modell-Bildausschnitt)
    cv2.rectangle(vis, (x0, y0), (x0 + side, y0 + side), (0, 220, 120), 2)

    banner_text = (
        f"Foto {step_idx + 1}/4 ({rel_angle} Grad) | "
        "[LEERTASTE/ENTER] Aufnahme | [ESC] Abbruch"
    )
    cv2.rectangle(vis, (0, 0), (w, 42), (20, 20, 20), -1)
    cv2.putText(
        vis,
        banner_text,
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis


def capture_four_camera_views(
    camera_index: int,
    width: int,
    height: int,
    force_headless: bool = False,
    save_dir: Optional[Path] = None,
) -> Tuple[List[np.ndarray], List[str]]:
    """
    Nimmt interaktiv 4 Fotos (0°, 90°, 180°, 270° im Uhrzeigersinn) über die USB-Kamera auf.
    Nutzt ein Live-Vorschaufenster, falls ein Display verfügbar ist, und fällt sonst
    automatisch auf die reine Terminal-Steuerung per [ENTER] zurück (ideal für SSH auf UNO Q).
    """
    cap = open_usb_camera(camera_index, width, height)
    use_gui = (not force_headless) and has_gui_display()
    rel_angles = (0, 90, 180, 270)

    captured_images: List[np.ndarray] = []
    captured_labels: List[str] = []
    window_name = "Taipei Edge GeoGuessr - Kamera (4x 90 Grad im Uhrzeigersinn)"

    print("\n--- USB-Kamera-Modus gestartet ---")
    print("Nimm nacheinander 4 Fotos auf und drehe dich dazwischen jeweils um ca. 90° nach rechts.")

    try:
        # Kurzes Einlaufen der Belichtungsautomatik der USB-Kamera
        for _ in range(5):
            cap.read()

        for idx, angle in enumerate(rel_angles):
            frame_captured: Optional[np.ndarray] = None

            if use_gui:
                print(
                    f"  -> Bereit für Foto {idx + 1}/4 (relativ {angle}°): "
                    "Drücke [LEERTASTE] oder [ENTER] im Kamerafenster ..."
                )
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise RuntimeError("Kamerabild konnte nicht gelesen werden.")

                    try:
                        preview = draw_preview_hud(frame, idx, angle)
                        cv2.imshow(window_name, preview)
                        key = cv2.waitKey(15) & 0xFF
                    except cv2.error:
                        # Automatischer Fallback, falls OpenCV ohne GUI-Support gebaut wurde
                        print("  [Info] Kein GUI-Fenster verfügbar – wechsle in den Terminal-Modus.")
                        use_gui = False
                        break

                    if key in (32, 13, 10):  # Leertaste oder Enter
                        frame_captured = frame.copy()
                        break
                    if key in (27, ord("q"), ord("Q")):  # ESC oder Q
                        raise KeyboardInterrupt("Aufnahme durch Nutzer abgebrochen.")

            if not use_gui and frame_captured is None:
                input(
                    f"  -> Richte Kamera auf {angle}° (Foto {idx + 1}/4) "
                    "und drücke [ENTER] im Terminal ..."
                )
                # Kamerapuffer leeren, damit garantiert ein aktuelles Bild gelesen wird
                ok, frame = False, None
                for _ in range(6):
                    ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("Kamerabild konnte im Headless-Modus nicht gelesen werden.")
                frame_captured = frame.copy()

            assert frame_captured is not None
            captured_images.append(frame_captured)
            label = f"cam_{angle:03d}.jpg"
            captured_labels.append(label)
            print(f"     [OK] Foto {idx + 1}/4 ({angle}°) aufgenommen ({frame_captured.shape[1]}x{frame_captured.shape[0]} px).")

            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                out_file = save_dir / label
                ok_enc, enc = cv2.imencode(".jpg", frame_captured, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if ok_enc:
                    enc.tofile(str(out_file))

    finally:
        cap.release()
        if use_gui:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    return captured_images, captured_labels


def preprocess_batch(images_bgr: List[np.ndarray]) -> np.ndarray:
    """
    Wandelt 4 BGR-Bilder in einen normalisierten Float32-Batch der Form (4, 3, 224, 224) um:
    1. Quadratischer Center-Crop (verhindert Verzerrung bei 16:9 USB-HD-Kameras)
    2. Resize auf 224x224
    3. BGR -> RGB & Skalierung auf [0.0, 1.0]
    4. ImageNet Mean/Std Normalisierung
    """
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    tensors: List[np.ndarray] = []

    for img in images_bgr:
        h, w = img.shape[:2]
        if h != w:
            side = min(h, w)
            y0 = (h - side) // 2
            x0 = (w - side) // 2
            img = img[y0 : y0 + side, x0 : x0 + side]

        if (img.shape[1], img.shape[0]) != IMAGE_SIZE:
            img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - mean) / std
        chw = np.transpose(norm, (2, 0, 1))
        tensors.append(chw)

    return np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalisiert Vektoren entlang der letzten Achse."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def create_onnx_session(model_path: Path, num_threads: int = 0) -> ort.InferenceSession:
    """Erstellt eine optimierte ONNX-Runtime-Session für Edge-CPUs."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"ONNX-Modell nicht gefunden: {model_path}\n"
            "Führe auf dem PC zuerst `python pc_pipeline/3_export_and_build_db.py` aus."
        )

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if num_threads > 0:
        sess_opts.intra_op_num_threads = num_threads

    return ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )


def load_vector_database(db_path: Path) -> Dict[str, np.ndarray]:
    """
    Lädt die lokale Offline-Vektordatenbank (`taipei_db.npz`) in den Arbeitsspeicher
    und konvertiert die `float16`-Embeddings für schnelles BLAS-MatMul in normiertes `float32`.
    """
    if not db_path.exists():
        raise FileNotFoundError(
            f"Vektordatenbank nicht gefunden: {db_path}\n"
            "Führe auf dem PC zuerst `python pc_pipeline/3_export_and_build_db.py` aus."
        )

    with np.load(str(db_path), allow_pickle=False) as data:
        embeddings_f16 = data["embeddings"]  # (N, 4, 512) in float16
        lats = data["lats"].astype(np.float64)
        lons = data["lons"].astype(np.float64)
        ids = data["ids"].astype(str)

    if embeddings_f16.ndim != 3 or embeddings_f16.shape[1:] != (4, EMBEDDING_DIM):
        raise ValueError(
            f"Unerwartete Datenbank-Shape {embeddings_f16.shape}; "
            f"erwartet wurde (N, 4, {EMBEDDING_DIM})."
        )

    embeddings_f32 = l2_normalize(embeddings_f16.astype(np.float32))
    return {
        "embeddings": np.ascontiguousarray(embeddings_f32),
        "lats": lats,
        "lons": lons,
        "ids": ids,
    }


def match_rotation_invariant(
    query_embeddings: np.ndarray,
    db_embeddings: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
) -> List[Dict[str, object]]:
    """
    Rotationsinvariantes Standort-Matching mittels Kosinus-Ähnlichkeit.

    Da der Nutzer bei Foto 1 in eine beliebige Himmelsrichtung starten kann, werden
    alle 4 zyklischen Rotationen der Query-Embeddings geprüft:
        (0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2)

    Effizienz-Trick für Edge-Hardware:
    Eine einzige Matrixmultiplikation `(4*N, 512) @ (512, 4)` berechnet sämtliche
    Richtungs-Paarähnlichkeiten auf einmal; danach werden die 4 zyklischen Spuren
    vektorisiert ausgewertet.
    """
    num_locations = db_embeddings.shape[0]
    if num_locations == 0:
        return []

    # Paarweise Kosinus-Ähnlichkeit: (N*4, 512) @ (512, 4) -> (N, 4, 4)
    # Achse 1 = DB-Himmelsrichtung (N, E, S, W), Achse 2 = Query-Foto-Index (0..3)
    db_flat = db_embeddings.reshape(num_locations * 4, EMBEDDING_DIM)
    sim_pairs = (db_flat @ query_embeddings.T).reshape(num_locations, 4, 4)

    # Scores für alle 4 zyklischen Rotationen berechnen -> Shape (4, N)
    rot_scores = np.empty((4, num_locations), dtype=np.float32)
    for rot_idx, (perm, _) in enumerate(CYCLIC_ROTATIONS):
        rot_scores[rot_idx] = (
            sim_pairs[:, 0, perm[0]]
            + sim_pairs[:, 1, perm[1]]
            + sim_pairs[:, 2, perm[2]]
            + sim_pairs[:, 3, perm[3]]
        ) * 0.25  # Mittelwert der 4 Richtungs-Kosinus-Ähnlichkeiten in [-1, +1]

    # Beste Rotation pro Referenzort auswählen
    best_rot_per_loc = np.argmax(rot_scores, axis=0)  # (N,)
    best_score_per_loc = rot_scores[best_rot_per_loc, np.arange(num_locations)]  # (N,)

    k = min(top_k, num_locations)
    top_indices = np.argsort(best_score_per_loc)[::-1][:k]

    results: List[Dict[str, object]] = []
    for rank_idx in top_indices:
        rot_id = int(best_rot_per_loc[rank_idx])
        perm, start_compass_label = CYCLIC_ROTATIONS[rot_id]
        mean_cos = float(best_score_per_loc[rank_idx])
        per_view_sims = [
            float(sim_pairs[rank_idx, db_dir, perm[db_dir]]) for db_dir in range(4)
        ]
        results.append(
            {
                "db_index": int(rank_idx),
                "mean_cosine_sim": mean_cos,
                "sum_cosine_sim": mean_cos * 4.0,
                "confidence_pct": max(0.0, min(100.0, mean_cos * 100.0)),
                "rotation_tuple": perm,
                "estimated_start_heading": start_compass_label,
                "per_view_sims": per_view_sims,
            }
        )
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI-Parser für die Edge-Lokalisierungs-App."""
    parser = argparse.ArgumentParser(
        description="Taipei Edge GeoGuessr – Offline-Standortbestimmung ohne PyTorch (ONNX Runtime)."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--camera",
        action="store_true",
        help="Nimmt 4 Live-Fotos über die USB-Kamera auf (Standardmodus).",
    )
    mode_group.add_argument(
        "--test-dir",
        type=Path,
        default=None,
        help="Pfad zu einem Ordner mit 4 Testbildern (0°, 90°, 180°, 270°) für Tests ohne Kamera.",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=f"Pfad zum ONNX-Modell (Standard: {DEFAULT_MODEL_FP32}).",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help=f"Nutzt das dynamisch INT8-quantisierte Modell ({DEFAULT_MODEL_INT8.name}).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Pfad zur lokalen Vektordatenbank (Standard: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=DEFAULT_CAM_INDEX,
        help=f"OpenCV Kamera-Index (Standard: {DEFAULT_CAM_INDEX}).",
    )
    parser.add_argument(
        "--cam-width",
        type=int,
        default=DEFAULT_CAM_WIDTH,
        help=f"Kamera-Breite in Pixeln (Standard: {DEFAULT_CAM_WIDTH}).",
    )
    parser.add_argument(
        "--cam-height",
        type=int,
        default=DEFAULT_CAM_HEIGHT,
        help=f"Kamera-Höhe in Pixeln (Standard: {DEFAULT_CAM_HEIGHT}).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Erzwingt Terminal-Kameraaufnahme ohne OpenCV-Vorschaufenster (für SSH).",
    )
    parser.add_argument(
        "--save-captures",
        action="store_true",
        help="Speichert aufgenommene Kamerafotos unter edge_app/captures/<zeitstempel>/.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Anzahl CPU-Threads für ONNX Runtime (0 = automatisch).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Anzahl auszugebender Top-Treffer (Standard: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Deaktiviert den einmaligen Dummy-Warmup-Lauf vor der Latenzmessung.",
    )
    return parser


def main() -> None:
    """Hauptablauf der Edge-Lokalisierung inklusive Latenz-Benchmark."""
    args = build_arg_parser().parse_args()

    model_path = args.model
    if model_path is None:
        model_path = DEFAULT_MODEL_INT8 if args.int8 else DEFAULT_MODEL_FP32

    print("=" * 74)
    print("Taipei Edge GeoGuessr – Offline Visual Place Recognition (ONNX Edge App)")
    print("=" * 74)
    print(f"ONNX-Modell     : {model_path.name} ({model_path})")
    print(f"Vektordatenbank : {args.db}")

    # 1. Modell & Datenbank vorab laden
    session = create_onnx_session(model_path=model_path, num_threads=args.threads)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    db = load_vector_database(args.db)
    num_db_locs = len(db["ids"])
    print(f"Referenzorte DB : {num_db_locs} Standorte (je 4 Richtungen x {EMBEDDING_DIM}D)")

    # Einmaliger Warmup-Pass vermeidet Kaltstart-Allokationsspitzen im Benchmark
    if not args.no_warmup:
        dummy = np.zeros((4, 3, IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=np.float32)
        session.run([output_name], {input_name: dummy})

    # 2. Vier Query-Ansichten laden (--test-dir) oder live aufnehmen (--camera als Standard)
    if args.test_dir is not None:
        images_bgr, image_names = load_images_from_directory(args.test_dir)
        print(f"Modus           : Test-Ordner ({args.test_dir})")
        print(f"Geladene Bilder : {', '.join(image_names)}")
    else:
        save_dir = None
        if args.save_captures:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            save_dir = EDGE_DIR / "captures" / stamp
        images_bgr, image_names = capture_four_camera_views(
            camera_index=args.camera_index,
            width=args.cam_width,
            height=args.cam_height,
            force_headless=args.headless,
            save_dir=save_dir,
        )
        if save_dir is not None:
            print(f"Kamerabilder gespeichert unter: {save_dir}")

    # 3. Preprocessing + ONNX-Inferenz + Rotationsinvariantes Matching mit exakter Zeitmessung
    t0 = time.perf_counter()
    batch_tensor = preprocess_batch(images_bgr)
    t1 = time.perf_counter()

    raw_out = session.run([output_name], {input_name: batch_tensor})[0]
    query_emb = l2_normalize(raw_out.astype(np.float32))
    t2 = time.perf_counter()

    matches = match_rotation_invariant(
        query_embeddings=query_emb,
        db_embeddings=db["embeddings"],
        top_k=args.top_k,
    )
    t3 = time.perf_counter()

    prep_ms = (t1 - t0) * 1000.0
    infer_ms = (t2 - t1) * 1000.0
    match_ms = (t3 - t2) * 1000.0
    infer_and_match_ms = infer_ms + match_ms
    total_ms = (t3 - t0) * 1000.0

    # 4. Top-K Standort-Ergebnisse ausgeben
    print("\n" + "=" * 74)
    print(f"TOP-{len(matches)} GESCHÄTZTE STANDORTE IN TAIPEH")
    print("=" * 74)

    for rank, m in enumerate(matches, start=1):
        idx = int(m["db_index"])
        lat = float(db["lats"][idx])
        lon = float(db["lons"][idx])
        pano_id = str(db["ids"][idx])
        mean_cos = float(m["mean_cosine_sim"])
        sum_cos = float(m["sum_cosine_sim"])
        conf_pct = float(m["confidence_pct"])
        rot_tuple = m["rotation_tuple"]
        start_dir = m["estimated_start_heading"]
        maps_url = f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}"

        print(f"#{rank} | GPS: {lat:.6f}, {lon:.6f}  (Mapillary-ID: {pano_id})")
        print(
            f"   Konfidenz / Cosine-Score : {mean_cos:.4f} ({conf_pct:.1f}%) "
            f"[Summe 4 Ansichten: {sum_cos:.4f} / 4.0000]"
        )
        print(
            f"   Geschätzte Startrichtung : Foto 1 zeigt nach {start_dir} "
            f"(Rotation {rot_tuple})"
        )
        print(f"   Google Maps              : {maps_url}")
        if rank < len(matches):
            print("-" * 74)

    # 5. Edge-AI Latenz-Benchmark ausgeben
    print("=" * 74)
    print("EDGE-AI LATENZ-BENCHMARK")
    print("-" * 74)
    print(f"  Preprocessing (4x Resize & Norm)  : {prep_ms:8.2f} ms")
    print(f"  Reine ONNX-Inferenz (Batch=4)     : {infer_ms:8.2f} ms")
    print(f"  Reines DB-Matching (4 Rotationen) : {match_ms:8.2f} ms")
    print(f"  Inferenz + Matching gesamt        : {infer_and_match_ms:8.2f} ms")
    print(f"  End-to-End Pipeline (inkl. Prep)  : {total_ms:8.2f} ms")
    print("=" * 74)


if __name__ == "__main__":
    main()
print("hello")