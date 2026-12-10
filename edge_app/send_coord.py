"""
Helper function to send GPS coordinates one by one to the Edge Web Dashboard.

Phase 1 (Manual CLI test):
    python3 edge_app/send_coord.py 25.04345 121.53520
    # Or run interactively and type "lat, lon" line by line:
    python3 edge_app/send_coord.py

Phase 2 (Automated integration in your localization script):
    from edge_app.send_coord import send_position
    send_position(lat, lon)
"""

from __future__ import annotations

import json
import sys
import urllib.request
from typing import Any, Dict


def send_position(
    lat: float,
    lon: float,
    server_url: str = "http://127.0.0.1:8080",
) -> Dict[str, Any]:
    """Sends a single (lat, lon) coordinate to the visualization dashboard."""
    endpoint = server_url.rstrip("/") + "/api/position"
    body = json.dumps({"lat": float(lat), "lon": float(lon)}).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        res = send_position(float(sys.argv[1].rstrip(",")), float(sys.argv[2]))
        print(f"Ping sent -> #{res['ping']['seq']}: ({res['ping']['lat']}, {res['ping']['lon']})")
        raise SystemExit(0)

    print("Interactive manual test — enter 'lat, lon' (or Ctrl+C to quit):")
    print("Example inside NTUT: 25.04345, 121.53520")
    try:
        while True:
            raw = input("lat, lon > ").strip()
            if not raw:
                continue
            parts = raw.replace(",", " ").split()
            if len(parts) < 2:
                print("  Please enter two numbers: latitude longitude")
                continue
            res = send_position(float(parts[0]), float(parts[1]))
            p = res["ping"]
            print(f"  -> Ping #{p['seq']} placed at ({p['lat']:.6f}, {p['lon']:.6f})")
    except (KeyboardInterrupt, EOFError):
        print("\nBye.")
