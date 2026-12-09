# Atlas AI — GPS-Denied Urban Visual Localization (Edge AI)

Real-time embedded **Visual Place Recognition (VPR)** system designed to localize a mobile platform in dense urban environments without GNSS signals (urban canyons, jammed/denied environments), deployed on an **Arduino UNO Q**.

---

## 1. Overview

In dense urban areas, satellite navigation suffers from multipath interference, signal blockage, and intentional jamming. **Atlas AI** solves this by matching live street-level camera frames against a compact, pre-indexed visual map of the environment directly on low-power edge hardware.

* **Viewpoint-Invariant Retrieval:** Powered by **EigenPlaces (ResNet-101)**, enabling robust place recognition even when the onboard camera approaches an intersection or facade from a different angle than the reference database.
* **Automated Map Ingestion:** Leverages crowdsourced, geotagged street-level imagery from **Mapillary** to build and update local reference maps without manual data collection campaigns.
* **Edge-Native Execution:** Optimized via **ONNX Runtime** (FP16/INT8) to run within strict embedded memory and compute constraints.

---

## 2. System Architecture

The system is decoupled into an **offline mapping/training pipeline** and an **online edge inference loop**:

```mermaid
flowchart LR
    subgraph Data["DATA (Mapillary)"]
        D1["Geotagged Street-Level Imagery"]
        D2["Peripheral Streets around NTUT Campus"]
    end

    subgraph Model["MODEL (EigenPlaces)"]
        M1["Backbone: ResNet-101"]
        M2["Aggregation: GeM Pooling + L2 Norm"]
    end

    subgraph PoC["PROOF OF CONCEPT (NTUT Campus — 100m × 100m)"]
        P1["Reference Index<br/>(Pre-computed Embeddings + GPS)"]
        P2["Edge Hardware<br/>(1080p Camera → Arduino UNO Q)"]
        P3["Nearest-Neighbor Retrieval<br/>(Cosine Similarity)"]
        P4["Estimated Position<br/>(Latitude, Longitude)"]

        P2 --> P3
        P1 <--> P3
        P3 --> P4
    end

    Data -- "Train / Fine-tune" --> Model
    Data -- "Scale (100m × 100m)" --> PoC
    Model -- "Edge Inference (ONNX)" --> PoC
```

### Core Technical Choices

* **Model (`EigenPlaces` — `ResNet-101` Backbone):**
  * Formulates VPR training by grouping images of the same physical place across diverse camera viewpoints and azimuths.
  * Replaces heavy local feature matching (e.g., NetVLAD) with **Generalized Mean (GeM) Pooling** followed by a linear projection and **L2 normalization**, producing compact global descriptors suited for fast cosine similarity search.
* **Data Pipeline (`Mapillary API`):**
  * Queries street-level sequences within a target geographic bounding box, filtering by GPS coordinates, capture quality, and camera heading.
  * Splits imagery into a **reference gallery** (known coordinates) and **query sequences** (unseen traversals under varying lighting/angles).
* **Edge Deployment (`Arduino UNO Q`):**
  * Exports the PyTorch model to **ONNX** and applies post-training quantization to reduce memory footprint and inference latency on the onboard ARM processor.

---

## 3. Proof of Concept (PoC) Scope & Scale

To validate the end-to-end pipeline under real-world urban conditions (dense signage, scooters, pedestrians, dynamic lighting), the PoC is scoped to a controlled perimeter around the **National Taipei University of Technology (NTUT)** campus:

```mermaid
graph TD
    A["1. Mapillary API Ingestion<br/>(100m × 100m NTUT Bounding Box)"] --> B["2. Offline Map Indexing<br/>(EigenPlaces ResNet-101 → L2 Embeddings)"]
    B --> C["3. Edge Deployment<br/>(ONNX Export & Quantization on Arduino UNO Q)"]
    C --> D["4. Live Field Test<br/>(Real-Time Retrieval + < 25m GPS Validation)"]
```

| Parameter | PoC Specification |
| :--- | :--- |
| **Target Environment** | Immediate peripheral streets surrounding **NTUT** (*National Taipei University of Technology*, Taipei) |
| **Spatial Scale** | **100 m × 100 m** dense urban grid (intersections, building facades, street furniture) |
| **Localization Criterion** | Prediction considered valid if retrieved match lies within **< 25 m** (standard VPR benchmark threshold) of ground-truth GPS |
| **Target Metrics** | `Recall@1`, `Recall@5`, inference latency (`ms/frame`), reference index RAM footprint (`MB`) |

---

## 4. Hardware Setup

| Component | Specification | Role |
| :--- | :--- | :--- |
| **Compute Unit** | Arduino UNO Q (`ABX00173` — Qualcomm MPU + STM32 MCU) | Runs ONNX Runtime VPR inference and nearest-neighbor search |
| **Vision Sensor** | Logitech Brio 105 (1080p USB Camera) | Captures live street-level query frames |
| **Power Supply** | Regulated 5V / 3A DC Supply | Ensures stable compute performance under sustained inference load |

---

## 5. Repository Structure

```text
├── configs/
│   └── ntut_poc.yaml        # Bounding box coordinates (100x100m), API keys, and model params
├── data/
│   ├── mapillary_raw/       # Downloaded street-level frames and GPS/heading metadata
│   └── reference_db/        # Serialized L2 embeddings (.npy/.faiss) and GPS lookup table
├── src/
│   ├── data_miner.py        # Mapillary API ingestion, deduplication, and spatial filtering
│   ├── model.py             # EigenPlaces (ResNet-101) wrapper and domain fine-tuning
│   ├── build_index.py       # Offline embedding extraction for the reference gallery
│   ├── export_onnx.py       # PyTorch → ONNX conversion and INT8/FP16 quantization
│   └── inference.py         # Live camera capture, embedding extraction, and top-K retrieval
├── scripts/
│   └── evaluate_recall.py   # Offline Recall@K and localization error (< 25m) benchmarking
├── pyproject.toml           # Package dependencies and build configuration
└── README.md
```

---

## 6. Getting Started

### Prerequisites & Installation

```bash
git clone [https://github.com/](https://github.com/)<mareckfrie>/Atlas-AI.git
cd Atlas-AI

conda create -n atlas-vpr python=3.11 -y
conda activate atlas-vpr
pip install -e .
```

### Step 1 — Ingest Mapillary Data (NTUT 100m × 100m Perimeter)

Configure your Mapillary access token and target bounding box in `configs/ntut_poc.yaml`, then run:

```bash
python src/data_miner.py --config configs/ntut_poc.yaml
```

### Step 2 — Fine-Tune & Build the Reference Map

```bash
# Optional: Domain adaptation on NTUT street sequences
python src/model.py --config configs/ntut_poc.yaml --train

# Generate offline reference embeddings and GPS index
python src/build_index.py --config configs/ntut_poc.yaml --output data/reference_db/
```

### Step 3 — Export to ONNX for Edge Deployment

```bash
python src/export_onnx.py \
  --weights checkpoints/eigenplaces_resnet101.pth \
  --output models/eigenplaces_int8.onnx \
  --quantize int8
```

### Step 4 — Run Live Localization on Arduino UNO Q

```bash
python src/inference.py \
  --model models/eigenplaces_int8.onnx \
  --index data/reference_db/ \
  --camera 0 \
  --top-k 5
```

---

## 7. Roadmap

- [x] Define system architecture and 100 m × 100 m NTUT PoC perimeter
- [ ] Automate Mapillary street-level ingestion and gallery/query split
- [ ] Benchmark `EigenPlaces (ResNet-101)` vs. lightweight backbones (`ResNet-18`) on ONNX Runtime
- [ ] Quantize model (INT8) and profile frame latency on Arduino UNO Q
- [ ] Integrate temporal filtering / IMU odometry fusion on STM32 to eliminate single-frame false positives