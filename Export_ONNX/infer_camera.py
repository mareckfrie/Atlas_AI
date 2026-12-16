"""
Live ONNX Runtime inference loop: camera -> EigenPlaces ONNX -> nearest place in ntut_db.npz.

Sequential capture/predict cycle (PyTorch-free, runs on the Arduino UNO Q):
    1. Grab a FRESH frame from the Logitech Brio 105 (1080p USB, MJPG @ 1920x1080).
    2. Preprocess exactly like build_ntut_db.py (center square crop -> resize -> ImageNet norm).
    3. Run the ONNX model (FP32 or Static INT8 QDQ) -> 512-D L2-normalized descriptor.
    4. Cosine-match against every view of every location in ntut_db.npz (N x 4 x 512).
    5. Print / publish the estimated position (MQTT + optional HTTP dashboard), then go back to 1.

The next photo is only taken once the previous prediction is finished, so the capture
rate adapts automatically to the model latency (no fixed timer to tune). Stale frames
queued in the camera driver during inference are flushed before each capture.

MQTT payload published after every prediction (topic/broker/port from config.yaml):
    {"lat": 25.042037, "lon": 121.534581, "latency_ms": 78.4, "fps": 12.8, "ram_used_mb": ...}
    latency_ms = full cycle (capture + preprocessing + inference + matching)
    fps        = 1000 / latency_ms

Dashboard: either HTTP (--dashboard-url / `dashboard.url` in config.yaml, no broker needed)
or MQTT (edge_app/dashboard.py --mqtt-broker <host> subscribes to the same topic).

Usage:
    # Live camera on /dev/video0, publish to the MQTT broker set in Export_ONNX/config.yaml
    python Export_ONNX/infer_camera.py 0

    # Same, plus push each estimate to the monitoring dashboard (edge_app/dashboard.py)
    python Export_ONNX/infer_camera.py 0 --dashboard-url http://127.0.0.1:8080

    # Offline test on a single image (no camera needed)
    python Export_ONNX/infer_camera.py --image path/to/street.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import onnxruntime as ort
import paho.mqtt.client as mqtt
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent

# Camera specs (README §4 Hardware Setup): Logitech Brio 105, 1080p USB camera
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 30

# Must match build_ntut_db.py / export_edge_model.py preprocessing
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
DB_HEADINGS = (0, 90, 180, 270)  # view order stored in ntut_db.npz


# ---------------------------------------------------------------------------
# Config & paths
# ---------------------------------------------------------------------------
def resolve_local(path: Path) -> Path:
    """Relative paths are looked up in the CWD first, then next to this script."""
    if path.is_absolute() or path.exists():
        return path
    candidate = SCRIPT_DIR / path
    return candidate if candidate.exists() else path


def load_config(config_path: Path) -> Dict[str, Any]:
    path = resolve_local(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ---------------------------------------------------------------------------
# Model & database
# ---------------------------------------------------------------------------
def create_session(model_path: Path, threads: int) -> ort.InferenceSession:
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path} (run export_edge_model.py first)")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def resolve_input_size(session: ort.InferenceSession, fallback: int) -> int:
    """Read the static H/W baked into the exported graph (only the batch axis is dynamic)."""
    shape = session.get_inputs()[0].shape  # e.g. ['batch', 3, 512, 512]
    h, w = shape[2], shape[3]
    if isinstance(h, int) and isinstance(w, int) and h == w:
        return h
    return fallback


def load_database(db_path: Path) -> Dict[str, Any]:
    """Load either a 3-D multi-view DB `(N, V, D)` or a 2-D single-view DB `(N, D)`."""
    if not db_path.exists():
        raise FileNotFoundError(f"Reference database not found: {db_path} (run build_ntut_db.py first)")
    with np.load(db_path, allow_pickle=False) as data:
        emb = data["embeddings"].astype(np.float32)
        lats = data["lats"].astype(np.float64)
        lons = data["lons"].astype(np.float64)
        ids = data["ids"].astype(str)
        raw_headings = data["headings"].astype(np.float32) if "headings" in data.files else None

    if emb.ndim == 3:
        n, views, dim = emb.shape
        flat = emb.reshape(n * views, dim)
        if raw_headings is not None and raw_headings.shape == (n, views):
            headings_2d: Optional[np.ndarray] = raw_headings
        elif raw_headings is not None and raw_headings.shape == (views,):
            headings_2d = np.broadcast_to(raw_headings[None, :], (n, views))
        elif views == len(DB_HEADINGS):
            headings_2d = np.broadcast_to(np.asarray(DB_HEADINGS, dtype=np.float32)[None, :], (n, views))
        else:
            headings_2d = None
    elif emb.ndim == 2:
        n, dim = emb.shape
        views = 1
        flat = emb
        if raw_headings is not None and raw_headings.shape == (n,):
            headings_2d = raw_headings[:, None]
        else:
            headings_2d = None
    else:
        raise ValueError(f"Unexpected embeddings shape {emb.shape}, expected (N, D) or (N, V, D)")

    if len(lats) != n or len(lons) != n or len(ids) != n:
        raise ValueError(
            f"DB length mismatch: embeddings has N={n}, but lats={len(lats)}, lons={len(lons)}, ids={len(ids)}"
        )

    flat /= np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12  # re-normalize after float16 cast
    return {
        "flat": np.ascontiguousarray(flat),
        "n": n,
        "views": views,
        "dim": dim,
        "lats": lats,
        "lons": lons,
        "ids": ids,
        "headings_2d": headings_2d,
    }


# ---------------------------------------------------------------------------
# Preprocessing & inference
# ---------------------------------------------------------------------------
def preprocess_bgr(frame_bgr: np.ndarray, size: int) -> np.ndarray:
    """BGR frame -> (1, 3, size, size) float32, identical to build_ntut_db.preprocess_pil."""
    h, w = frame_bgr.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    crop = frame_bgr[y0:y0 + side, x0:x0 + side]
    if crop.shape[0] != size:
        # INTER_AREA ~ PIL antialiased bilinear when downscaling 1080 -> size
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = (np.transpose(rgb, (2, 0, 1)) - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def predict(session: ort.InferenceSession, db: Dict[str, Any], frame_bgr: np.ndarray,
            size: int, top_k: int) -> Dict[str, Any]:
    input_name = session.get_inputs()[0].name

    t0 = time.perf_counter()
    tensor = preprocess_bgr(frame_bgr, size)
    t1 = time.perf_counter()
    desc = session.run(None, {input_name: tensor})[0][0].astype(np.float32)
    desc /= np.linalg.norm(desc) + 1e-12
    t2 = time.perf_counter()

    # Cosine similarity against every stored view, keep the best view per location
    sims = (db["flat"] @ desc).reshape(db["n"], db["views"])
    best_view = np.argmax(sims, axis=1)
    best_score = sims[np.arange(db["n"]), best_view]
    order = np.argsort(-best_score)[: min(top_k, db["n"])]
    t3 = time.perf_counter()

    headings_2d = db.get("headings_2d")
    matches: List[Dict[str, Any]] = []
    for idx in order:
        view = int(best_view[idx])
        heading_deg = (
            int(round(float(headings_2d[idx, view]))) % 360
            if headings_2d is not None
            else None
        )
        matches.append({
            "id": str(db["ids"][idx]),
            "lat": float(db["lats"][idx]),
            "lon": float(db["lons"][idx]),
            "score": float(best_score[idx]),
            "heading_deg": heading_deg,
        })

    return {
        "matches": matches,
        "prep_ms": (t1 - t0) * 1000.0,
        "infer_ms": (t2 - t1) * 1000.0,
        "match_ms": (t3 - t2) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {index} (check `ls /dev/video*`)")

    # 1080p over USB needs MJPG (raw YUYV is limited to a few FPS at this resolution)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # honored by V4L2 on most drivers

    # Let auto-exposure / white balance settle
    for _ in range(10):
        cap.read()
    return cap


def capture_fresh_frame(cap: cv2.VideoCapture, flush: int) -> np.ndarray:
    """Drop frames queued during the previous inference, then decode a fresh one."""
    for _ in range(flush):
        cap.grab()  # grab() skips JPEG decoding -> cheap
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError("Camera frame read failed")
    return frame


# ---------------------------------------------------------------------------
# Board RAM telemetry (Linux /proc — zero external dependencies)
# ---------------------------------------------------------------------------
def read_board_ram() -> Dict[str, float]:
    """Read system RAM (/proc/meminfo) and process RSS (/proc/self/status) in MB."""
    stats: Dict[str, float] = {}

    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        kb: Dict[str, int] = {}
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                kb[key] = int(parts[0])
        total_kb = kb.get("MemTotal", 0)
        avail_kb = kb.get(
            "MemAvailable",
            kb.get("MemFree", 0) + kb.get("Buffers", 0) + kb.get("Cached", 0),
        )
        if total_kb > 0:
            used_kb = max(0, total_kb - avail_kb)
            stats["ram_total_mb"] = round(total_kb / 1024.0, 1)
            stats["ram_available_mb"] = round(avail_kb / 1024.0, 1)
            stats["ram_used_mb"] = round(used_kb / 1024.0, 1)
            stats["ram_pct"] = round(100.0 * used_kb / total_kb, 1)

    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split(":", 1)[1].strip().split()
                if parts and parts[0].isdigit():
                    stats["proc_rss_mb"] = round(int(parts[0]) / 1024.0, 1)
                break

    return stats


# ---------------------------------------------------------------------------
# Output (console, HTTP dashboard, MQTT)
# ---------------------------------------------------------------------------
def push_to_dashboard(
    url: str,
    lat: float,
    lon: float,
    ram: Optional[Dict[str, float]] = None,
    infer_ms: Optional[float] = None,
    latency_ms: Optional[float] = None,
) -> None:
    payload: Dict[str, Any] = {"lat": lat, "lon": lon}
    if ram:
        payload.update(ram)
    if infer_ms is not None:
        payload["infer_ms"] = round(infer_ms, 1)
    if latency_ms is not None and latency_ms > 0:
        payload["latency_ms"] = round(latency_ms, 1)
        payload["fps"] = round(1000.0 / latency_ms, 1)
    req = urllib.request.Request(
        url.rstrip("/") + "/api/position",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=2.0):
        pass


def setup_mqtt(config: Dict[str, Any]) -> tuple[Optional[mqtt.Client], Optional[str]]:
    """Create a non-blocking MQTT client from config.yaml (`mqtt: broker/port/topic`).

    Returns (None, None) when no broker is configured, so the camera loop still runs.
    Uses connect_async + loop_start: the broker may come up later and the client
    reconnects by itself, without ever blocking the inference loop.
    """
    cfg = config.get("mqtt") or {}
    broker = cfg.get("broker")
    port = int(cfg.get("port") or 1883)
    topic = cfg.get("topic") or "atlas/position"
    if not broker:
        print("[mqtt] No broker set in config.yaml (mqtt.broker) -> MQTT publishing disabled")
        return None, None

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="atlas_uno_q_infer")
    client.connect_async(broker, port, keepalive=60)
    client.loop_start()
    print(f"[mqtt] Publishing to {broker}:{port} on topic '{topic}'")
    return client, topic


def publish_mqtt(client: Optional[mqtt.Client], topic: Optional[str],
                 best: Dict[str, Any], latency_ms: float) -> None:
    """Publish coordinates + latency + fps. QoS 0 and skipped while disconnected, so an
    unreachable broker can never queue messages in RAM on the 4 GB board."""
    if client is None or topic is None or not client.is_connected():
        return
    fps = round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0
    payload = {
        "lat": round(best["lat"], 6),
        "lon": round(best["lon"], 6),
        "latency_ms": round(latency_ms, 2),
        "fps": fps,
        **read_board_ram(),  # ram_used_mb / ram_total_mb / proc_rss_mb -> dashboard RAM block
    }
    client.publish(topic, json.dumps(payload), qos=0)


def report(cycle: int, result: Dict[str, Any], capture_ms: float, dashboard_url: Optional[str]) -> float:
    """Print the prediction, push it to the dashboard, and return the full cycle latency (ms)."""
    best = result["matches"][0]
    ram = read_board_ram()
    total = capture_ms + result["prep_ms"] + result["infer_ms"] + result["match_ms"]
    fps = 1000.0 / total if total > 0 else 0.0
    heading = f"{best['heading_deg']}°" if best["heading_deg"] is not None else "n/a"
    ram_str = (
        f" | RAM {ram['ram_used_mb']:.0f}/{ram['ram_total_mb']:.0f} MB ({ram['ram_pct']:.1f}%)"
        if "ram_used_mb" in ram and "ram_total_mb" in ram
        else ""
    )
    print(
        f"[#{cycle:04d}] lat={best['lat']:.6f} lon={best['lon']:.6f} "
        f"score={best['score']:.3f} facing~{heading} id={best['id']} | "
        f"capture {capture_ms:.0f} ms, infer {result['infer_ms']:.0f} ms, "
        f"total {total:.0f} ms ({fps:.1f} FPS){ram_str}",
        flush=True,
    )
    for rank, m in enumerate(result["matches"][1:], start=2):
        print(f"         #{rank} {m['lat']:.6f}, {m['lon']:.6f} (score {m['score']:.3f})")

    if dashboard_url:
        try:
            push_to_dashboard(
                dashboard_url,
                best["lat"],
                best["lon"],
                ram=ram,
                infer_ms=result["infer_ms"],
                latency_ms=total,
            )
        except Exception as exc:  # dashboard down must never stop localization
            print(f"         [warn] dashboard push failed: {exc}")
    return total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description="Atlas AI — live ONNX Runtime camera localization loop")
    p.add_argument("video_flux", type=int, nargs="?", default=None,
                   help="Camera index (/dev/videoN). Overrides --camera when given")
    p.add_argument("--config", type=Path, default=Path("config.yaml"),
                   help="YAML config (model + mqtt broker/port/topic). Looked up next to this script too")
    p.add_argument("--model", type=Path, default=None, help="ONNX model (default: `model` key of config.yaml)")
    p.add_argument("--db", type=Path, default=Path("ntut_two_streets_dense_db.npz"))
    p.add_argument("--camera", type=int, default=0, help="OpenCV camera index (/dev/videoN)")
    p.add_argument("--image", type=Path, default=None, help="Run once on an image file instead of the camera")
    p.add_argument("--input-size", type=int, default=512, help="Fallback if the ONNX input H/W is dynamic")
    p.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op threads (UNO Q: 4x Cortex-A53)")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--flush", type=int, default=4, help="Stale frames dropped before each capture")
    p.add_argument("--min-interval", type=float, default=0.0,
                   help="Optional minimum seconds between two captures (0 = capture as soon as prediction ends)")
    p.add_argument("--dashboard-url", type=str, default=None, help="e.g. http://127.0.0.1:8080")
    p.add_argument("--show", action="store_true", help="Show the captured frame (needs a display)")
    args = p.parse_args()

    config = load_config(args.config)
    model_path = resolve_local(args.model if args.model is not None
                               else Path(config.get("model") or "eigenplaces_r101_int8.onnx"))
    db_path = resolve_local(args.db)

    session = create_session(model_path, args.threads)
    size = resolve_input_size(session, args.input_size)
    db = load_database(db_path)
    print(f"Model: {model_path.name} | input {size}x{size} | threads {args.threads}")
    print(f"DB   : {db['n']} locations x {db['views']} views x {db['dim']}-D ({db_path})")

    # Warm-up so the first real prediction is not penalized by allocation
    session.run(None, {session.get_inputs()[0].name: np.zeros((1, 3, size, size), dtype=np.float32)})

    mqtt_client, topic = setup_mqtt(config)

    # Dashboard (HTTP): --dashboard-url wins, else `dashboard.url` from config.yaml
    dashboard_url = args.dashboard_url or (config.get("dashboard") or {}).get("url")
    if dashboard_url:
        print(f"[dashboard] Pushing positions to {dashboard_url}")

    try:
        if args.image is not None:
            frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
            if frame is None:
                raise FileNotFoundError(f"Cannot read image: {args.image}")
            result = predict(session, db, frame, size, args.top_k)
            latency_ms = report(1, result, 0.0, dashboard_url)
            publish_mqtt(mqtt_client, topic, result["matches"][0], latency_ms)
            return 0

        ##########################################################################
        # Live camera flux -> ONNX prediction -> MQTT (lat, long, latency_ms, fps)
        ##########################################################################
        cam_index = args.video_flux if args.video_flux is not None else args.camera
        cap = open_camera(cam_index)
        print(f"Camera {cam_index} opened at "
              f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} — Ctrl+C to stop")

        cycle = 0
        try:
            while True:
                cycle_start = time.perf_counter()

                frame = capture_fresh_frame(cap, args.flush)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
                if blur_score < 90:
                    if args.show:
                        cv2.imshow("Atlas AI — last captured frame", frame)
                        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                            break
                    continue
                capture_ms = (time.perf_counter() - cycle_start) * 1000.0

                result = predict(session, db, frame, size, args.top_k)  # blocks until prediction is done
                cycle += 1
                latency_ms = report(cycle, result, capture_ms, dashboard_url)
                publish_mqtt(mqtt_client, topic, result["matches"][0], latency_ms)

                if args.show:
                    cv2.imshow("Atlas AI — last captured frame", frame)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break

                remaining = args.min_interval - (time.perf_counter() - cycle_start)
                if remaining > 0:
                    time.sleep(remaining)
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            cap.release()
            if args.show:
                cv2.destroyAllWindows()
        ##########################################################################
        ##########################################################################
        ##########################################################################
    finally:
        if mqtt_client is not None:
            mqtt_client.loop_stop()
            mqtt_client.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
