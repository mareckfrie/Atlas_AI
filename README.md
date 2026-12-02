# Taipei Edge GeoGuessr

Complete **offline Edge AI project** for Visual Place Recognition in Taipei - developed on Windows and designed for 1:1 execution on a **Qualcomm Arduino UNO Q** (Debian Linux, 4 GB RAM, 32 GB storage, USB HD camera).

The system captures 4 photos at 90° clockwise intervals (0°, 90°, 180°, 270° relative to an arbitrary starting direction), computes the four image embeddings using a **CosPlace model (ResNet-18 backbone, 512D)** exported to ONNX, and determines the most likely GPS location offline via **rotation-invariant cosine similarity** against a compact local `float16` vector database.

---

## Project Structure & Strict Architecture Split

```text
Final Edge AI/
├── config.yaml                       # Central YAML configuration (paths, BBox, 224x224, 512D, edge)
├── config.py                         # YAML configuration loader (PyYAML + stdlib fallback)
├── .env.example                      # Template for MAPILLARY_ACCESS_TOKEN
├── requirements_pc.txt               # PC dependencies (incl. PyTorch, ONNX, Mapillary)
├── requirements_edge.txt             # Lightweight edge dependencies (ONLY onnxruntime, opencv, numpy)
│
├── pc_pipeline/                      # 1. OFFLINE PREPARATION (development PC only)
│   ├── 1_fetch_mapillary.py          # Downloads 360° panoramas via Mapillary Graph API v4 (+ auto-tiling)
│   ├── 2_slice_panoramas.py          # Projects 360° panoramas into 4x 90° perspectives (cv2.remap)
│   └── 3_export_and_build_db.py      # Exports CosPlace to ONNX (+ INT8) & builds taipei_db.npz
│
├── data/                             # Intermediate PC pipeline cache (stays on PC)
│   ├── raw_panos/                    # Downloaded 360° panorama images (<id>.jpg)
│   ├── sliced/                       # Undistorted perspective images (<id>/000.jpg .. 270.jpg)
│   └── metadata.json                 # GPS coordinates & compass angles of all locations
│
└── edge_app/                         # 2. LIVE EDGE APP (for Arduino UNO Q - NO PyTorch!)
    ├── locate.py                     # CLI localization (--camera / --test-dir) + latency benchmark
    ├── models/
    │   ├── cosplace_r18.onnx         # Exported FP32 model
    │   └── cosplace_r18_int8.onnx    # Dynamically INT8-quantized model
    └── data/
        └── taipei_db.npz             # Compact offline vector database (float16 embeddings + GPS)
```

---

## Part 1: Preparation & Testing on Windows PC

### 1. Virtual Environment & Install Packages
Using **venv**:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements_pc.txt
```
*(Alternatively with **Anaconda / Conda**, Python 3.11-3.12 recommended for maximum ONNX/PyTorch wheel compatibility:)*
```powershell
conda create -n taipei-geo python=3.12 -y
conda activate taipei-geo
pip install -r requirements_pc.txt
```

### 2. Configure Mapillary Access Token
Copy `.env.example` to `.env` and enter your token from the [Mapillary Developer Dashboard](https://www.mapillary.com/dashboard/developers):
```powershell
Copy-Item .env.example .env
# Add to .env: MAPILLARY_ACCESS_TOKEN=MLY|...
```

### 3. Run the Offline Pipeline

**Step 1 - Download 360° panoramas from Taipei:**
```powershell
# Default test area in Taipei (121.530,25.040,121.538,25.046):
python pc_pipeline/1_fetch_mapillary.py

# Later for all of Taipei (automatic tiling < 0.01 sq deg + 15m minimum spacing):
python pc_pipeline/1_fetch_mapillary.py --full-taipei --min-distance-m 15
```

**Step 2 - Convert panoramas into 4 undistorted perspectives (0°, 90°, 180°, 270°):**
```powershell
python pc_pipeline/2_slice_panoramas.py
```

**Step 3 - Export CosPlace (ResNet-18) to ONNX (+ INT8) & build database:**
```powershell
python pc_pipeline/3_export_and_build_db.py
```
> **Tip:** With `python pc_pipeline/3_export_and_build_db.py --export-only`, you can test the ONNX/INT8 export before downloading from Mapillary.

### 4. Local Functional Test on PC
```powershell
# A) Quick offline test with 4 perspective images of any reference location:
python edge_app/locate.py --test-dir data/sliced/<A_PANO_ID>

# B) Comparison with the dynamically INT8-quantized model:
python edge_app/locate.py --test-dir data/sliced/<A_PANO_ID> --int8

# C) Live test with connected USB webcam (Space/Enter for 4 captures):
python edge_app/locate.py --camera
```

---

## Part 2: Deployment on the Qualcomm Arduino UNO Q (Debian Linux)

### 1. Which files need to be copied?
**Only** the lightweight runtime files are transferred to the Arduino UNO Q (neither PyTorch nor the large raw data in `data/` or `pc_pipeline/` are needed):

- `requirements_edge.txt`
- `config.yaml` and `config.py` *(optional - `edge_app/locate.py` has identical fallback defaults and also runs completely standalone)*
- `edge_app/` including:
  - `edge_app/locate.py`
  - `edge_app/models/cosplace_r18.onnx` *(and optionally `cosplace_r18_int8.onnx`)*
  - `edge_app/data/taipei_db.npz`

Transfer e.g. via `scp` from the Windows PC:
```powershell
scp -r requirements_edge.txt config.yaml config.py edge_app user@<ARDUINO_UNO_Q_IP>:~/taipei_geoguessr/
```

### 2. Installation on the Arduino UNO Q
```bash
cd ~/taipei_geoguessr
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements_edge.txt
```
*(If X11/Desktop is not installed on Debian, `opencv-python-headless` can alternatively be used in `requirements_edge.txt` - `locate.py` automatically detects SSH/headless mode.)*

### 3. Live Execution & Edge Benchmark on the Board
```bash
# Default mode with USB camera (4x 90° clockwise via Space/Enter):
python edge_app/locate.py --camera

# Explicitly in pure SSH terminal mode without monitor & saving the 4 photos:
python edge_app/locate.py --camera --headless --save-captures

# Benchmark: test FP32 vs. INT8 as well as fixed CPU thread count:
python edge_app/locate.py --camera --int8 --threads 4
```

The terminal then outputs the **Top-3 GPS coordinates**, the **cosine confidence score**, the **estimated compass direction of the first photo**, direct **Google Maps links**, and the itemized **preprocessing, ONNX inference, and matching latencies in milliseconds**.
