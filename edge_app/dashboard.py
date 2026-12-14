"""
Atlas AI — Minimal GPS Satellite Map Visualization Dashboard (`edge_app/dashboard.py`).

Pure visualization web server (zero external Python packages):
- Serves a static GPS satellite map image around NTUT Campus + margins (`ntut_map.png`).
- Receives estimated coordinates `(lat, lon)` one by one on `POST /api/position`.
- Resolves the nearest street address (OpenStreetMap Nominatim with offline fallback).
- Streams each coordinate & resolved address live via Server-Sent Events (`/api/events`).

Start server:
    python3 edge_app/dashboard.py --port 8080
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import queue
import threading
import urllib.parse
import urllib.request
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EDGE_DIR: Path = Path(__file__).resolve().parent
STATIC_DIR: Path = EDGE_DIR / "static"
META_PATH: Path = STATIC_DIR / "map_meta.json"

# Lightweight local landmarks/roads for instant offline nearest-address fallback
LOCAL_PLACES: List[Tuple[str, float, float]] = [
    ("NTUT Main Campus, Sec. 3, Zhongxiao E. Rd.", 25.04315, 121.53469),
    ("NTUT East Campus, Sec. 3, Zhongxiao E. Rd.", 25.04335, 121.53745),
    ("MRT Zhongxiao Xinsheng Station", 25.04229, 121.53284),
    ("Guanghua Digital Plaza, Civic Blvd.", 25.04524, 121.53216),
    ("Huashan 1914 Creative Park, Sec. 1, Bade Rd.", 25.04461, 121.52918),
    ("Zhongshan Girls' High School, Chang'an E. Rd.", 25.04930, 121.53807),
    ("Sec. 3, Zhongxiao E. Rd.", 25.04195, 121.53520),
    ("Sec. 1, Xinsheng S. Rd.", 25.04080, 121.53310),
    ("Sec. 1, Jianguo S. Rd.", 25.04420, 121.53645),
    ("Civic Blvd. Sec. 3", 25.04515, 121.53520),
    ("Sec. 2, Bade Rd.", 25.04565, 121.53500),
    ("Sec. 3, Ren'ai Rd.", 25.03808, 121.53550),
]

_ADDRESS_CACHE: Dict[Tuple[float, float], str] = {}
_ADDRESS_LOCK = threading.Lock()


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def offline_nearest_address(lat: float, lon: float) -> str:
    best_name = "Taipei"
    best_dist = float("inf")
    for name, plat, plon in LOCAL_PLACES:
        d = haversine_m(lat, lon, plat, plon)
        if d < best_dist:
            best_dist = d
            best_name = name
    return f"Near {best_name} (~{int(round(best_dist))} m), Taipei"


def format_nominatim_address(data: Dict[str, Any]) -> Optional[str]:
    addr = data.get("address") or {}
    if not isinstance(addr, dict):
        return None

    road = addr.get("road") or addr.get("pedestrian") or addr.get("footway") or ""
    house = str(addr.get("house_number") or "").strip()
    if house:
        house_clean = house[:-1] if house.endswith("號") else house
        street_part = f"No. {house_clean}, {road}" if road else f"No. {house_clean}"
    else:
        street_part = road

    district = (
        addr.get("suburb")
        or addr.get("city_district")
        or addr.get("borough")
        or addr.get("town")
        or ""
    )
    city = addr.get("city") or addr.get("county") or ""
    place_name = (
        str(data.get("name") or "").strip()
        or addr.get("amenity")
        or addr.get("building")
        or addr.get("railway")
        or ""
    )

    parts: List[str] = []
    if place_name and place_name != road:
        parts.append(place_name)
    if street_part:
        parts.append(street_part)
    if district:
        parts.append(district)
    if city and city not in district:
        parts.append(city)

    if parts:
        return ", ".join(parts)
    disp = str(data.get("display_name") or "").strip()
    return disp or None


def resolve_nearest_address(lat: float, lon: float) -> str:
    """Resolves nearest street address via Nominatim (cached), falling back to local landmarks."""
    key = (round(lat, 5), round(lon, 5))
    with _ADDRESS_LOCK:
        cached = _ADDRESS_CACHE.get(key)
    if cached:
        return cached

    resolved: Optional[str] = None
    try:
        qs = urllib.parse.urlencode(
            {
                "format": "jsonv2",
                "lat": f"{lat:.6f}",
                "lon": f"{lon:.6f}",
                "zoom": 18,
                "addressdetails": 1,
                "accept-language": "en",
            }
        )
        url = f"https://nominatim.openstreetmap.org/reverse?{qs}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "NTUT-AtlasAI-EdgeDashboard/1.0 (Taipei Tech)"},
        )
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        resolved = format_nominatim_address(payload)
    except Exception:
        resolved = None

    final_addr = resolved or offline_nearest_address(lat, lon)
    with _ADDRESS_LOCK:
        if len(_ADDRESS_CACHE) > 512:
            _ADDRESS_CACHE.clear()
        _ADDRESS_CACHE[key] = final_addr
    return final_addr


def load_map_meta() -> Dict[str, Any]:
    if META_PATH.exists():
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    return {
        "image": "/ntut_map.png",
        "width_px": 1360,
        "height_px": 1360,
        "zoom": 17,
        "tile_px": 256,
        "world_px": 33554432,
        "crop_origin_x": 28104438,
        "crop_origin_y": 14364233,
        "center_lat": 25.04345,
        "center_lon": 121.53520,
        "north_lat": 25.050059,
        "south_lat": 25.036840,
        "west_lon": 121.527908,
        "east_lon": 121.542499,
    }


class PingStore:
    """Thread-safe store receiving coordinates and board RAM telemetry and broadcasting SSE."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pings: List[Dict[str, Any]] = []
        self._telemetry: Optional[Dict[str, Any]] = None
        self._seq: int = 0
        self._subscribers: List[queue.Queue[str]] = []
        self._meta: Dict[str, Any] = load_map_meta()

    @staticmethod
    def _extract_telemetry(raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        keys = (
            "ram_total_mb", "ram_used_mb", "ram_available_mb", "ram_pct", "proc_rss_mb",
            "infer_ms", "latency_ms", "fps",
        )
        parsed: Dict[str, Any] = {}
        for k in keys:
            val = raw.get(k)
            if val is None or val == "":
                continue
            num = float(val)
            if math.isfinite(num) and num >= 0.0:
                parsed[k] = round(num, 1)
        if not parsed:
            return None
        if (
            "ram_pct" not in parsed
            and "ram_used_mb" in parsed
            and parsed.get("ram_total_mb", 0) > 0
        ):
            parsed["ram_pct"] = round(100.0 * parsed["ram_used_mb"] / parsed["ram_total_mb"], 1)
        if (
            "ram_available_mb" not in parsed
            and "ram_total_mb" in parsed
            and "ram_used_mb" in parsed
        ):
            parsed["ram_available_mb"] = round(
                max(0.0, parsed["ram_total_mb"] - parsed["ram_used_mb"]), 1
            )
        parsed["time_local"] = datetime.now().strftime("%H:%M:%S")
        return parsed

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=32)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast_locked(self, event: str, data: Dict[str, Any]) -> None:
        frame = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"
        for q in list(self._subscribers):
            try:
                q.put_nowait(frame)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(frame)
                except Exception:
                    pass

    def _resolve_async(self, seq: int, lat: float, lon: float) -> None:
        address = resolve_nearest_address(lat, lon)
        with self._lock:
            for item in self._pings:
                if item["seq"] == seq:
                    item["address"] = address
                    item["address_pending"] = False
                    break
            self._broadcast_locked("address", {"seq": seq, "address": address})

    def add_ping(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        lat_raw = raw.get("lat", raw.get("latitude"))
        lon_raw = raw.get("lon", raw.get("lng", raw.get("longitude")))
        if lat_raw is None or lon_raw is None:
            raise ValueError("Payload must include 'lat' and 'lon'.")

        lat = float(lat_raw)
        lon = float(lon_raw)
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise ValueError("Coordinates must be finite numbers.")
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise ValueError("Coordinates out of valid GPS range.")

        meta = load_map_meta()
        self._meta = meta
        in_map = (
            meta["south_lat"] <= lat <= meta["north_lat"]
            and meta["west_lon"] <= lon <= meta["east_lon"]
        )
        now = datetime.now(timezone.utc)

        key = (round(lat, 5), round(lon, 5))
        with _ADDRESS_LOCK:
            cached_addr = _ADDRESS_CACHE.get(key)

        telemetry = self._extract_telemetry(raw)

        with self._lock:
            self._seq += 1
            seq = self._seq
            ping: Dict[str, Any] = {
                "seq": seq,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "in_map": in_map,
                "address": cached_addr or "Finding nearest address…",
                "address_pending": cached_addr is None,
                "timestamp": now.isoformat(),
                "time_local": datetime.now().strftime("%H:%M:%S"),
            }
            if telemetry is not None:
                self._telemetry = telemetry
                ping["telemetry"] = telemetry
            self._pings.append(ping)
            if len(self._pings) > 100:
                self._pings = self._pings[-100:]
            self._broadcast_locked("ping", ping)

        if cached_addr is None:
            threading.Thread(
                target=self._resolve_async, args=(seq, lat, lon), daemon=True
            ).start()

        return ping

    def update_telemetry(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        telemetry = self._extract_telemetry(raw)
        if telemetry is None:
            raise ValueError("Payload must include at least one RAM metric (e.g. 'ram_used_mb', 'ram_total_mb').")
        with self._lock:
            self._telemetry = telemetry
            self._broadcast_locked("telemetry", telemetry)
            return telemetry

    def clear(self) -> None:
        with self._lock:
            self._pings.clear()
            self._seq = 0
            self._broadcast_locked("clear", {"cleared": True})

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            self._meta = load_map_meta()
            return {
                "map": self._meta,
                "current": self._pings[-1] if self._pings else None,
                "pings": list(self._pings),
                "telemetry": self._telemetry,
            }


def make_handler(store: PingStore):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def _serve_file(self, rel_name: str) -> None:
            clean = rel_name.lstrip("/") or "index.html"
            path = (STATIC_DIR / clean).resolve()
            if not str(path).startswith(str(STATIC_DIR.resolve())) or not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            data = path.read_bytes()
            mime, _ = mimetypes.guess_type(str(path))
            if path.suffix == ".html":
                mime = "text/html; charset=utf-8"
            elif path.suffix == ".css":
                mime = "text/css; charset=utf-8"
            elif path.suffix == ".js":
                mime = "application/javascript; charset=utf-8"
            elif path.suffix == ".json":
                mime = "application/json; charset=utf-8"

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            route = self.path.split("?", 1)[0]
            if route == "/api/state":
                self._send_json(HTTPStatus.OK, store.snapshot())
                return

            if route == "/api/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                sub = store.subscribe()
                try:
                    init = f"event: snapshot\ndata: {json.dumps(store.snapshot(), ensure_ascii=False, separators=(',', ':'))}\n\n"
                    self.wfile.write(init.encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            msg = sub.get(timeout=15.0)
                            self.wfile.write(msg.encode("utf-8"))
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    store.unsubscribe(sub)
                return

            if route in ("/", "/index.html"):
                self._serve_file("index.html")
                return
            self._serve_file(route)

        def do_POST(self) -> None:
            route = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"

            if route == "/api/clear":
                store.clear()
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if route in ("/api/position", "/api/ping"):
                try:
                    payload = json.loads(raw.decode("utf-8") or "{}")
                    ping = store.add_ping(payload)
                    print(f"[Ping #{ping['seq']}] lat={ping['lat']:.6f}, lon={ping['lon']:.6f}", flush=True)
                    self._send_json(HTTPStatus.OK, {"ok": True, "ping": ping})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if route == "/api/telemetry":
                try:
                    payload = json.loads(raw.decode("utf-8") or "{}")
                    telemetry = store.update_telemetry(payload)
                    self._send_json(HTTPStatus.OK, {"ok": True, "telemetry": telemetry})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Unknown route"})

    return Handler


def start_mqtt_listener(store: PingStore, broker: str, port: int, topic: str) -> Optional[Any]:
    """Subscribe to the inference topic and turn every message into a ping on the map.

    Expected JSON payload (published by Export_ONNX/infer_camera.py):
        {"lat": ..., "lon": ..., "latency_ms": ..., "fps": ...}  (+ optional ram_* fields)
    paho-mqtt is imported lazily so the dashboard stays dependency-free without --mqtt-broker.
    """
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        print("[mqtt] paho-mqtt not installed (pip install paho-mqtt) -> MQTT listener disabled")
        return None

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="atlas_dashboard")

    def on_connect(cl, userdata, flags, reason_code, properties=None):
        print(f"[mqtt] Connected to {broker}:{port} ({reason_code}) -> subscribing to '{topic}'", flush=True)
        cl.subscribe(topic, qos=0)  # re-subscribe on every (re)connection

    def on_message(cl, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("payload must be a JSON object")
            ping = store.add_ping(payload)
            print(f"[MQTT Ping #{ping['seq']}] lat={ping['lat']:.6f}, lon={ping['lon']:.6f}", flush=True)
        except Exception as exc:
            print(f"[mqtt] Ignored message on '{msg.topic}': {exc}", flush=True)

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect_async(broker, port, keepalive=60)
    client.loop_start()
    return client


def main() -> int:
    parser = argparse.ArgumentParser(description="NTUT GPS Map Ping Visualization Dashboard")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--mqtt-broker", type=str, default=None,
                        help="MQTT broker host to subscribe to (e.g. localhost). Omit to disable MQTT")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument("--mqtt-topic", type=str, default="atlas/position")
    args = parser.parse_args()

    store = PingStore()
    mqtt_client = None
    if args.mqtt_broker:
        mqtt_client = start_mqtt_listener(store, args.mqtt_broker, args.mqtt_port, args.mqtt_topic)
    meta = load_map_meta()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    url = f"http://localhost:{args.port}"

    print("=" * 68)
    print("Atlas AI — NTUT GPS Satellite Visualization Dashboard")
    print("=" * 68)
    print(f"Open in Browser : {url}")
    print(f"POST Coordinates: {url}/api/position   (JSON: {{\"lat\": ..., \"lon\": ...}})")
    print(
        f"GPS Map Bounds  : N {meta['north_lat']} .. S {meta['south_lat']} | "
        f"W {meta['west_lon']} .. E {meta['east_lon']}"
    )
    print("=" * 68)

    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if mqtt_client is not None:
            mqtt_client.loop_stop()
            mqtt_client.disconnect()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
