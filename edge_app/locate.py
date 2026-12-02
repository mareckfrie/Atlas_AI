"""
Taipei Edge GeoGuessr - Live localization on the edge device (`edge_app/locate.py`).

Target platform:
    Qualcomm Arduino UNO Q (Debian Linux, 4 GB RAM, 32 GB Flash, USB HD camera)
    as well as Windows PC for local development & testing.

STRICT ARCHITECTURE REQUIREMENT:
    This script does NOT use PyTorch / Torchvision, only:
    - `onnxruntime`
    - `opencv-python` (`cv2`)
    - `numpy`
    - Python standard library

Modes:
    1. `--camera` (default):
       Opens the USB camera and lets the user capture 4 photos sequentially
       using Space or Enter at 90° clockwise intervals (0°, 90°, 180°, 270°
       relative to an arbitrary starting direction). Automatically supports
       headless SSH without a monitor!
    2. `--test-dir <path>`:
       Loads 4 test images from a folder (e.g. `data/sliced/<pano_id>`).

Usage examples:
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
# Path & configuration setup (reads `config.yaml` via `config.py` when present,
# and falls back to standalone defaults if only `edge_app/` is on the UNO Q!)
# ============================================================================
EDGE_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = EDGE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import config as _cfg  # type: ignore
except ImportError:
    _cfg = None  # type: ignore

IMAGE_SIZE: Tuple[int, int] = (224, 224)
EMBEDDING_DIM: int = 512
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_CAM_INDEX: int = 0
DEFAULT_CAM_WIDTH: int = 1280
DEFAULT_CAM_HEIGHT: int = 720
DEFAULT_TOP_K: int = 3
DEFAULT_MODEL_FP32: Path = EDGE_DIR / "models" / "cosplace_r18.onnx"
DEFAULT_MODEL_INT8: Path = EDGE_DIR / "models" / "cosplace_r18_int8.onnx"
DEFAULT_DB_PATH: Path = EDGE_DIR / "data" / "taipei_db.npz"
ACTIVE_CONFIG_PATH: Optional[Path] = None


def _sync_from_config() -> None:
    """Synchronizes module-level defaults from the active `config` module."""
    global IMAGE_SIZE, EMBEDDING_DIM, IMAGENET_MEAN, IMAGENET_STD
    global DEFAULT_CAM_INDEX, DEFAULT_CAM_WIDTH, DEFAULT_CAM_HEIGHT, DEFAULT_TOP_K
    global DEFAULT_MODEL_FP32, DEFAULT_MODEL_INT8, DEFAULT_DB_PATH, ACTIVE_CONFIG_PATH

    if _cfg is None:
        return

    IMAGE_SIZE = _cfg.IMAGE_SIZE
    EMBEDDING_DIM = _cfg.EMBEDDING_DIM
    IMAGENET_MEAN = _cfg.IMAGENET_MEAN
    IMAGENET_STD = _cfg.IMAGENET_STD
    DEFAULT_CAM_INDEX = _cfg.DEFAULT_CAMERA_INDEX
    DEFAULT_CAM_WIDTH = _cfg.DEFAULT_CAMERA_WIDTH
    DEFAULT_CAM_HEIGHT = _cfg.DEFAULT_CAMERA_HEIGHT
    DEFAULT_TOP_K = _cfg.TOP_K_RESULTS
    DEFAULT_MODEL_FP32 = _cfg.ONNX_MODEL_FP32_PATH
    DEFAULT_MODEL_INT8 = _cfg.ONNX_MODEL_INT8_PATH
    DEFAULT_DB_PATH = _cfg.VECTOR_DB_PATH
    ACTIVE_CONFIG_PATH = _cfg.CONFIG_PATH


_sync_from_config()

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# All 4 cyclic permutations of the query embeddings (q0, q1, q2, q3) against
# the database directions (North=0°, East=90°, South=180°, West=270°) as well as
# the resulting actual compass heading of the 1st user photo:
CYCLIC_ROTATIONS: Tuple[Tuple[Tuple[int, int, int, int], str], ...] = (
    ((0, 1, 2, 3), "North (0°)"),
    ((1, 2, 3, 0), "West (270°)"),
    ((2, 3, 0, 1), "South (180°)"),
    ((3, 0, 1, 2), "East (90°)"),
)


def read_image_bgr(path: Path) -> np.ndarray:
    """Reliably reads an image (including Unicode/special-character paths) in BGR format."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image file: {path}")
    return img


def load_images_from_directory(test_dir: Path) -> Tuple[List[np.ndarray], List[str]]:
    """Loads the first 4 sorted images from a test directory."""
    if not test_dir.exists() or not test_dir.is_dir():
        raise FileNotFoundError(f"Test directory does not exist: {test_dir}")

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
            f"Only {len(candidates)} images found in folder '{test_dir}' - "
            "exactly 4 views (0°, 90°, 180°, 270°) are required."
        )

    selected = candidates[:4]
    images = [read_image_bgr(p) for p in selected]
    names = [p.name for p in selected]
    return images, names


def has_gui_display() -> bool:
    """Checks on Linux (e.g. SSH on Arduino UNO Q) whether a graphical display is active."""
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def open_usb_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    """Opens the USB camera cross-platform (V4L2 on Debian Linux, default on Windows)."""
    if sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open USB camera with index {camera_index}! "
            "Check the USB connection (on Linux e.g. `ls /dev/video*`)."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    return cap


def draw_preview_hud(frame: np.ndarray, step_idx: int, rel_angle: int) -> np.ndarray:
    """Draws a square 1:1 target frame and control hints onto the camera preview image."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    side = min(h, w)
    x0 = (w - side) // 2
    y0 = (h - side) // 2

    # Square center-crop frame (matches the model's input crop exactly)
    cv2.rectangle(vis, (x0, y0), (x0 + side, y0 + side), (0, 220, 120), 2)

    banner_text = (
        f"Photo {step_idx + 1}/4 ({rel_angle} deg) | "
        "[SPACE/ENTER] Capture | [ESC] Cancel"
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
    Interactively captures 4 photos (0°, 90°, 180°, 270° clockwise) via the USB camera.
    Uses a live preview window if a display is available, and otherwise falls back
    automatically to pure terminal control via [ENTER] (ideal for SSH on UNO Q).
    """
    cap = open_usb_camera(camera_index, width, height)
    use_gui = (not force_headless) and has_gui_display()
    rel_angles = (0, 90, 180, 270)

    captured_images: List[np.ndarray] = []
    captured_labels: List[str] = []
    window_name = "Taipei Edge GeoGuessr - Camera (4x 90 deg clockwise)"

    print("\n--- USB Camera Mode Started ---")
    print("Capture 4 photos sequentially, turning approx. 90° to the right between each shot.")

    try:
        # Brief warm-up for USB camera auto-exposure
        for _ in range(5):
            cap.read()

        for idx, angle in enumerate(rel_angles):
            frame_captured: Optional[np.ndarray] = None

            if use_gui:
                print(
                    f"  -> Ready for photo {idx + 1}/4 (relative {angle}°): "
                    "Press [SPACE] or [ENTER] in the camera window ..."
                )
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise RuntimeError("Could not read camera frame.")

                    try:
                        preview = draw_preview_hud(frame, idx, angle)
                        cv2.imshow(window_name, preview)
                        key = cv2.waitKey(15) & 0xFF
                    except cv2.error:
                        # Automatic fallback if OpenCV was built without GUI support
                        print("  [Info] No GUI window available - switching to terminal mode.")
                        use_gui = False
                        break

                    if key in (32, 13, 10):  # Space or Enter
                        frame_captured = frame.copy()
                        break
                    if key in (27, ord("q"), ord("Q")):  # ESC or Q
                        raise KeyboardInterrupt("Capture cancelled by user.")

            if not use_gui and frame_captured is None:
                input(
                    f"  -> Point camera to {angle}° (Photo {idx + 1}/4) "
                    "and press [ENTER] in the terminal ..."
                )
                # Flush camera buffer to guarantee a fresh frame is read
                ok, frame = False, None
                for _ in range(6):
                    ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("Could not read camera frame in headless mode.")
                frame_captured = frame.copy()

            assert frame_captured is not None
            captured_images.append(frame_captured)
            label = f"cam_{angle:03d}.jpg"
            captured_labels.append(label)
            print(f"     [OK] Photo {idx + 1}/4 ({angle}°) captured ({frame_captured.shape[1]}x{frame_captured.shape[0]} px).")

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
    Converts 4 BGR images into a normalized float32 batch of shape (4, 3, 224, 224):
    1. Square center crop (prevents distortion on 16:9 USB HD cameras)
    2. Resize to 224x224
    3. BGR -> RGB & scale to [0.0, 1.0]
    4. ImageNet mean/std normalization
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
    """L2-normalizes vectors along the last axis."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def create_onnx_session(model_path: Path, num_threads: int = 0) -> ort.InferenceSession:
    """Creates an optimized ONNX Runtime session for edge CPUs."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"ONNX model not found: {model_path}\n"
            "Run `python pc_pipeline/3_export_and_build_db.py` on the PC first."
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
    Loads the local offline vector database (`taipei_db.npz`) into memory
    and converts `float16` embeddings into normalized `float32` for fast BLAS matmul.
    """
    if not db_path.exists():
        raise FileNotFoundError(
            f"Vector database not found: {db_path}\n"
            "Run `python pc_pipeline/3_export_and_build_db.py` on the PC first."
        )

    with np.load(str(db_path), allow_pickle=False) as data:
        embeddings_f16 = data["embeddings"]  # (N, 4, 512) in float16
        lats = data["lats"].astype(np.float64)
        lons = data["lons"].astype(np.float64)
        ids = data["ids"].astype(str)

    if embeddings_f16.ndim != 3 or embeddings_f16.shape[1:] != (4, EMBEDDING_DIM):
        raise ValueError(
            f"Unexpected database shape {embeddings_f16.shape}; "
            f"expected (N, 4, {EMBEDDING_DIM})."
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
    top_k: Optional[int] = None,
) -> List[Dict[str, object]]:
    """
    Rotation-invariant location matching via cosine similarity.

    Because the user can start photo 1 facing any compass direction, all 4 cyclic
    rotations of the query embeddings are evaluated:
        (0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2)

    Efficiency trick for edge hardware:
    A single matrix multiplication `(4*N, 512) @ (512, 4)` computes all pairwise
    directional similarities at once; then the 4 cyclic traces are evaluated
    in a vectorized manner.
    """
    num_locations = db_embeddings.shape[0]
    if num_locations == 0:
        return []

    # Pairwise cosine similarity: (N*4, 512) @ (512, 4) -> (N, 4, 4)
    # Axis 1 = DB compass direction (N, E, S, W), Axis 2 = query photo index (0..3)
    db_flat = db_embeddings.reshape(num_locations * 4, EMBEDDING_DIM)
    sim_pairs = (db_flat @ query_embeddings.T).reshape(num_locations, 4, 4)

    # Compute scores for all 4 cyclic rotations -> shape (4, N)
    rot_scores = np.empty((4, num_locations), dtype=np.float32)
    for rot_idx, (perm, _) in enumerate(CYCLIC_ROTATIONS):
        rot_scores[rot_idx] = (
            sim_pairs[:, 0, perm[0]]
            + sim_pairs[:, 1, perm[1]]
            + sim_pairs[:, 2, perm[2]]
            + sim_pairs[:, 3, perm[3]]
        ) * 0.25  # Mean of the 4 directional cosine similarities in [-1, +1]

    # Select best rotation per reference location
    best_rot_per_loc = np.argmax(rot_scores, axis=0)  # (N,)
    best_score_per_loc = rot_scores[best_rot_per_loc, np.arange(num_locations)]  # (N,)

    resolved_top_k = DEFAULT_TOP_K if top_k is None else top_k
    k = min(resolved_top_k, num_locations)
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
    """CLI argument parser for the edge localization app."""
    parser = argparse.ArgumentParser(
        description="Taipei Edge GeoGuessr - Offline localization without PyTorch (ONNX Runtime)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ACTIVE_CONFIG_PATH,
        help=f"Path to YAML configuration file (default: {ACTIVE_CONFIG_PATH or 'built-in defaults'}).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--camera",
        action="store_true",
        help="Captures 4 live photos using the USB camera (default mode).",
    )
    mode_group.add_argument(
        "--test-dir",
        type=Path,
        default=None,
        help="Path to a folder with 4 test images (0°, 90°, 180°, 270°) for testing without a camera.",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=f"Path to the ONNX model (default: {DEFAULT_MODEL_FP32}).",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help=f"Uses the dynamically INT8-quantized model ({DEFAULT_MODEL_INT8.name}).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Path to the local vector database (default: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=DEFAULT_CAM_INDEX,
        help=f"OpenCV camera index (default: {DEFAULT_CAM_INDEX}).",
    )
    parser.add_argument(
        "--cam-width",
        type=int,
        default=DEFAULT_CAM_WIDTH,
        help=f"Camera width in pixels (default: {DEFAULT_CAM_WIDTH}).",
    )
    parser.add_argument(
        "--cam-height",
        type=int,
        default=DEFAULT_CAM_HEIGHT,
        help=f"Camera height in pixels (default: {DEFAULT_CAM_HEIGHT}).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Forces terminal camera capture without an OpenCV preview window (for SSH).",
    )
    parser.add_argument(
        "--save-captures",
        action="store_true",
        help="Saves captured camera photos under edge_app/captures/<timestamp>/.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Number of CPU threads for ONNX Runtime (0 = automatic).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of top matches to output (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Disables the one-time dummy warmup run before latency measurement.",
    )
    return parser


def main() -> None:
    """Main flow for edge localization including latency benchmark."""
    if _cfg is not None:
        _cfg.apply_cli_config_override()
        _sync_from_config()
    args = build_arg_parser().parse_args()

    model_path = args.model
    if model_path is None:
        model_path = DEFAULT_MODEL_INT8 if args.int8 else DEFAULT_MODEL_FP32

    print("=" * 74)
    print("Taipei Edge GeoGuessr - Offline Visual Place Recognition (ONNX Edge App)")
    print("=" * 74)
    if ACTIVE_CONFIG_PATH is not None:
        print(f"Config File     : {ACTIVE_CONFIG_PATH}")
    print(f"ONNX Model      : {model_path.name} ({model_path})")
    print(f"Vector Database : {args.db}")

    # 1. Preload model & database
    session = create_onnx_session(model_path=model_path, num_threads=args.threads)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    db = load_vector_database(args.db)
    num_db_locs = len(db["ids"])
    print(f"Reference DB    : {num_db_locs} locations (4 directions x {EMBEDDING_DIM}D each)")

    # One-time warmup pass avoids cold-start allocation spikes in the benchmark
    if not args.no_warmup:
        dummy = np.zeros((4, 3, IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=np.float32)
        session.run([output_name], {input_name: dummy})

    # 2. Load four query views (--test-dir) or capture live (--camera as default)
    if args.test_dir is not None:
        images_bgr, image_names = load_images_from_directory(args.test_dir)
        print(f"Mode            : Test directory ({args.test_dir})")
        print(f"Loaded images   : {', '.join(image_names)}")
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
            print(f"Camera images saved to: {save_dir}")

    # 3. Preprocessing + ONNX inference + rotation-invariant matching with exact timing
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

    # 4. Print Top-K location results
    print("\n" + "=" * 74)
    print(f"TOP-{len(matches)} ESTIMATED LOCATIONS IN TAIPEI")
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

        print(f"#{rank} | GPS: {lat:.6f}, {lon:.6f}  (Mapillary ID: {pano_id})")
        print(
            f"   Confidence / Cosine Score : {mean_cos:.4f} ({conf_pct:.1f}%) "
            f"[Sum 4 views: {sum_cos:.4f} / 4.0000]"
        )
        print(
            f"   Estimated Start Heading   : Photo 1 faces {start_dir} "
            f"(rotation {rot_tuple})"
        )
        print(f"   Google Maps               : {maps_url}")
        if rank < len(matches):
            print("-" * 74)

    # 5. Print Edge-AI latency benchmark
    print("=" * 74)
    print("EDGE-AI LATENCY BENCHMARK")
    print("-" * 74)
    print(f"  Preprocessing (4x Resize & Norm)  : {prep_ms:8.2f} ms")
    print(f"  Pure ONNX Inference (Batch=4)     : {infer_ms:8.2f} ms")
    print(f"  Pure DB Matching (4 Rotations)    : {match_ms:8.2f} ms")
    print(f"  Inference + Matching Total        : {infer_and_match_ms:8.2f} ms")
    print(f"  End-to-End Pipeline (incl. Prep)  : {total_ms:8.2f} ms")
    print("=" * 74)


if __name__ == "__main__":
    main()
