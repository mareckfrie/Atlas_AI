# Taipei Edge GeoGuessr

Offline **Visual Place Recognition** in Taipei: capture 4 photos (~90° apart clockwise) and determine your GPS position locally on a **Qualcomm Arduino UNO Q** (Debian Linux, 4 GB RAM, USB HD camera) — **no internet, no GPS, and no PyTorch on the edge device**.

---

## How It Works

1. **Offline Prep (PC):** Download 360° street-level panoramas from Mapillary, project each into 4 undistorted 90°-FOV perspective views (`0°`, `90°`, `180°`, `270°` aligned via `compass_angle`), and encode them with **CosPlace (ResNet-18, 512-D)** into a compact `float16` vector database (`taipei_db.npz`).
2. **Model Export:** Export CosPlace to ONNX (`cosplace_r18.onnx`, 43.6 MB FP32) and a dynamically quantized INT8 variant (`cosplace_r18_int8.onnx`, 11.0 MB).
3. **Live Edge Inference (`edge_app/`):** Capture 4 views via USB camera (or `--test-dir`), run ONNX Runtime (`CPUExecutionProvider`), and perform **rotation-invariant cosine similarity matching** across all 4 cyclic shifts `(0,1,2,3)` … `(3,0,1,2)` so the user can start facing any direction.

---

## Architecture (Strict Split)

```text
├── config.yaml                  # Central YAML config (paths, BBox, 224x224, 512-D, edge)
├── config.py                    # YAML config loader (PyYAML + stdlib fallback)
├── pc_pipeline/                 # PC ONLY (PyTorch + Mapillary API)
│   ├── 1_fetch_mapillary.py     # Fetch 360° panos (auto-tiling < 0.01 sq deg)
│   ├── 2_slice_panoramas.py     # Equirectangular -> 4x 90° perspective crops
│   └── 3_export_and_build_db.py # Export ONNX (FP32 + INT8) & build taipei_db.npz
└── edge_app/                    # EDGE DEVICE ONLY (onnxruntime, cv2, numpy)
    ├── locate.py                # CLI (--camera / --test-dir) + latency benchmark
    ├── models/                  # cosplace_r18.onnx & cosplace_r18_int8.onnx
    └── data/                    # taipei_db.npz (float16 embeddings + GPS)
```

---

## Quick Run (Edge / Testing)

Install edge dependencies (on Arduino UNO Q or PC):
```bash
pip install -r requirements_edge.txt
```

Run localization & latency benchmark:
```bash
# Test with 4 images in a folder (FP32 / INT8)
python edge_app/locate.py --test-dir path/to/4_images
python edge_app/locate.py --test-dir path/to/4_images --int8

# Live USB camera (press Space/Enter 4 times, turning ~90° right each time)
python edge_app/locate.py --camera
```

Outputs the **Top-3 GPS coordinates**, cosine confidence score, estimated starting compass direction, Google Maps links, and per-stage latency in milliseconds (`preprocessing`, `ONNX inference`, `DB matching`).
