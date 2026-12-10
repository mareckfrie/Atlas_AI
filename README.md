# Atlas AI — GPS-Denied Urban Visual Localization (Edge AI)

Real-time embedded **Visual Place Recognition (VPR)** system designed to localize a mobile platform in dense urban environments without GNSS signals (urban canyons, jammed/denied environments), deployed on a **Qualcomm Arduino UNO Q**.

---

## 1. Overview

In dense urban areas, satellite navigation suffers from multipath interference, signal blockage, and intentional jamming. **Atlas AI** solves this by matching live street-level camera frames against a compact, pre-indexed visual map of the environment directly on low-power edge hardware.

* **Targeted Transfer Learning from PyTorch Hub:** Loads official pretrained **EigenPlaces (`ResNet-101`, 512-D)** weights from **Torch Hub** (`gmberton/eigenplaces`), freezes early and mid convolutional blocks (`conv1` through `layer3`), and fine-tunes **only the last convolutional stage (`layer4`) and the aggregation head (`GeM` + `FC Linear`)** on NTUT street sequences.
* **Automated Leakage-Free Map Ingestion:** Leverages geotagged 360° street-level imagery from **Mapillary** around the NTUT campus with sequence-disjoint splits for training, 4-view evaluation, and INT8 calibration.
* **Edge-Native Execution & Live Monitoring:** Exports a static-patched ONNX graph quantized to **Static INT8 (QDQ)** alongside a `float16` 4-view vector database (`ntut_db.npz`), paired with a zero-dependency live satellite monitoring dashboard (`edge_app/`).

---

## 2. System Architecture

The system is decoupled into an **offline domain-adaptation & indexing pipeline** (PC / GPU) and an **online PyTorch-free edge inference & visualization loop** (Arduino UNO Q):

```mermaid
flowchart LR
    subgraph Hub["PYTORCH HUB"]
        H1["gmberton/eigenplaces (Pretrained ResNet-101)"]
    end

    subgraph Data["DATA PIPELINE (Mapillary — NTUT)"]
        D1["360° Panoramas (root_datafolder)"]
        D2["Sequence-Disjoint Split (Train / 4-View Eval / INT8 Calib)"]
        D1 --> D2
    end

    subgraph Train["PARTIAL FINE-TUNING (train_ntut.py)"]
        F1["Frozen CNN Stages: conv1 .. layer3 (requires_grad = False)"]
        T1["Unfrozen Last CNN Stage: layer4 (Trainable)"]
        T2["Unfrozen Aggregation: GeM Pooling + FC Linear 2048 -> 512 + L2Norm (Trainable)"]
        F1 --> T1 --> T2
    end

    subgraph Export["EDGE EXPORT & INDEXING"]
        E1["Static INT8 QDQ ONNX Model (eigenplaces_r101_int8.onnx)"]
        E2["4-View float16 Vector DB (ntut_db.npz: N x 4 x 512)"]
    end

    subgraph Edge["EDGE RUNTIME (Arduino UNO Q)"]
        R1["USB Camera (4 Cardinal Views)"]
        R2["ONNX Runtime CPU + Cyclic 4-View Cosine Matching"]
        R3["Estimated Position (Lat, Lon) -> Satellite Dashboard (edge_app)"]
        R1 --> R2 --> R3
    end

    H1 -- "Load Pretrained Weights" --> F1
    H1 -- "Load Pretrained Weights" --> T1
    H1 -- "Load Pretrained Weights" --> T2
    D2 -- "Fine-Tune (CosFace + Zero-Shot Gate)" --> T1
    D2 -- "Calibration & Reference Gallery" --> Export
    T2 -- "GeM ReduceMean Patch + QDQ" --> E1
    E1 --> E2
    E1 --> R2
    E2 --> R2
```

### Model Architecture & Partial Fine-Tuning Strategy

To adapt **EigenPlaces (`ResNet-101`)** to Taipei's street appearance (vertical signage, arcades, scooters, tropical foliage) without overfitting on a campus-scale dataset, **only the final convolutional stage and the aggregation layers are unfrozen**:

```mermaid
flowchart LR
    IN["Input RGB Crop (3 x H x W)"] --> STEM

    subgraph Backbone["CNN BACKBONE (Torch Hub: gmberton/eigenplaces — ResNet-101)"]
        direction LR
        subgraph Frozen["FROZEN WEIGHTS (requires_grad = False)"]
            direction LR
            STEM["conv1 + bn1 + maxpool"] --> L1["layer1"] --> L2["layer2"] --> L3["layer3"]
        end
        subgraph TrainCNN["UNFROZEN LAST CNN STAGE (Trainable)"]
            L4["layer4 (2048 ch)"]
        end
        L3 --> L4
    end

    subgraph Agg["AGGREGATION HEAD (Unfrozen — Trainable)"]
        direction LR
        N1["L2Norm"] --> GEM["GeM Pooling (trainable p)"] --> FLAT["Flatten"] --> FC["FC Linear (2048 -> 512)"] --> N2["L2Norm"]
    end

    L4 --> N1
    N2 --> EMB["512-D Global Place Descriptor"]
    EMB -. "Training Only (lr = 1e-3)" .-> CF["CosFace Margin Classifiers"]

    style Frozen fill:#1e293b,stroke:#64748b,stroke-width:1.5px,color:#f8fafc
    style TrainCNN fill:#7c2d12,stroke:#f97316,stroke-width:2px,color:#fff7ed
    style Agg fill:#7c2d12,stroke:#f97316,stroke-width:2px,color:#fff7ed
```

| Module | Source Weights | Training State | Learning Rate | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`conv1` .. `layer3`** | Torch Hub (`gmberton/eigenplaces`) | **Frozen** (`requires_grad=False`) | `0` | Preserves general low- and mid-level urban edges, textures, and perspective invariance learned on large-scale street datasets. |
| **`layer4` (Last CNN Stage)** | Torch Hub (`gmberton/eigenplaces`) | **Unfrozen (Trainable)** | `1e-5` | Adapts high-level semantic and structural feature maps to NTUT / Taipei architecture without catastrophic forgetting. |
| **Aggregation (`GeM` + `FC Linear`)** | Torch Hub (`gmberton/eigenplaces`) | **Unfrozen (Trainable)** | `1e-5` | Refines the Generalized Mean pooling exponent `p` and the `2048 -> 512` linear projection followed by `L2Norm` for cosine retrieval. |
| **CosFace Classifiers** | Xavier-initialized per group | **Trainable (Train Only)** | `1e-3` | Enforces large-margin angular separation across lateral (`0°`) and frontal (`90°`) EigenPlaces spatial cells; discarded at ONNX export. |

> **Zero-Shot Validation Gate (`train_ntut.py`):** Before fine-tuning begins, the unmodified Torch Hub model is benchmarked on the sequence-disjoint validation set (`eval_zeroshot.py`) and saved to `checkpoints/best_model.pth`. Checkpoints overwrite the baseline **only** when fine-tuning strictly improves 4-view `Recall@1 (< 25 m)`.

---

## 3. Proof of Concept (PoC) Scope & Scale

The PoC targets the urban perimeter surrounding **National Taipei University of Technology (NTUT)** in central Taipei:

| Parameter | PoC Specification |
| :--- | :--- |
| **Target Environment** | Peripheral streets and intersections surrounding **NTUT** (*National Taipei University of Technology*, Taipei) |
| **Validation Protocol** | Strict **sequence-disjoint** gallery/query split + automated zero-leakage audit (`prepare_eval_and_calib.py`) |
| **Localization Criterion** | Retrieved match within **< 25 m** (and **< 10 m** high-precision tier) of ground-truth GPS via cyclic 4-view cosine fusion |
| **Target Metrics** | 4-View & Single-View `Recall@1/3/5`, median / P90 localization error (`m`), CPU INT8 latency (`ms`), index size (`MB`) |

---

## 4. Hardware Setup

| Component | Specification | Role |
| :--- | :--- | :--- |
| **Compute Unit** | Qualcomm Arduino UNO Q (`ABX00173` — Dragonwing QRB2210 ARM Cortex-A53, 4 GB RAM) | Runs PyTorch-free ONNX Runtime CPU inference, 4-view cosine matching, and web monitoring server |
| **Vision Sensor** | Logitech Brio 105 (1080p USB Camera) | Captures street-level query views |
| **Power Supply** | Regulated 5V / 3A DC Supply | Sustains continuous edge inference and Wi-Fi telemetry |

---

## 5. Repository Structure

```text
├── download_ntut_dataset.py     # Step 1: Fetch & format Mapillary 360° NTUT panoramas into root_datafolder/
├── prepare_eval_and_calib.py    # Step 2: Sequence-disjoint Train / 4-View Eval / INT8 Calibration split
├── eval_zeroshot.py             # Step 2b: Zero-Shot baseline evaluation (Single-View & 4-View R@K)
├── train_ntut.py                # Step 3: Torch Hub load + partial fine-tuning (layer4 + GeM + FC Linear)
├── export_edge_model.py         # Step 4: Static GeM patch + ONNX FP32 & Static INT8 (QDQ) export
├── build_ntut_db.py             # Step 5: Build compact float16 ntut_db.npz (N x 4 x 512) & CPU benchmark
│
├── eigenplaces_model/           # EigenPlaces ResNet/VGG network definition & GeM / L2Norm layers
├── datasets/                    # EigenPlaces spatial cell grouping (SVD focal points) & evaluation loaders
├── augmentations.py             # GPU batch ColorJitter & RandomResizedCrop
├── cosface_loss.py              # Large-margin cosine product classifier (CosFace)
│
├── edge_app/                    # PyTorch-free Edge Visualization & Coordinate Receiver
│   ├── dashboard.py             # Zero-dependency HTTP + SSE live satellite monitoring server
│   ├── send_coord.py            # CLI & Python helper (`send_position(lat, lon)`) to push live GPS fixes
│   └── static/                  # Tactical dark mission console UI, calibrated NTUT satellite map & OSM roads
│
├── requirements_pc.txt          # Offline training & ONNX export dependencies (PC / GPU)
├── requirements_edge.txt        # Lightweight edge runtime dependencies (Arduino UNO Q — no PyTorch)
└── README.md
```

---

## 6. End-to-End Pipeline Usage

### Step 1 — Download & Split Mapillary NTUT Panoramas
```bash
# Download 360° panoramas around NTUT (requires MAPILLARY_TOKEN in .env)
python download_ntut_dataset.py --min-distance-m 5 --max-panos 800

# Build sequence-disjoint train_panos/, eval_dataset/{database,queries}, and calibration/
python prepare_eval_and_calib.py --source-dir root_datafolder/path --out-dir work_data
```

### Step 2 — Zero-Shot Baseline & Partial Fine-Tuning (`layer4 + GeM + FC Linear`)
```bash
# Evaluate pretrained Torch Hub EigenPlaces ResNet-101 baseline
python eval_zeroshot.py --eval-dir work_data/eval_dataset --out-ckpt checkpoints/best_model.pth

# Fine-tune ONLY layer4 + GeM + FC Linear (conv1..layer3 frozen)
python train_ntut.py \
  --train_dataset_folder work_data/train_panos \
  --val_dataset_folder work_data/eval_dataset \
  --out_ckpt checkpoints/best_model.pth
```

### Step 3 — Export Static INT8 ONNX & Build `float16` Reference Database
```bash
# Patch GeM to static ReduceMean, export FP32 ONNX, and calibrate Static INT8 (QDQ)
python export_edge_model.py \
  --ckpt checkpoints/best_model.pth \
  --calib-dir work_data/calibration \
  --out-dir edge_artifacts

# Encode 4-view float16 reference database (ntut_db.npz) and run CPU retrieval benchmark
python build_ntut_db.py \
  --int8-model edge_artifacts/eigenplaces_r101_int8.onnx \
  --fp32-model edge_artifacts/eigenplaces_r101_fp32.onnx \
  --eval-dir work_data/eval_dataset \
  --out-db edge_artifacts/ntut_db.npz
```

### Step 4 — Launch the Edge Monitoring Dashboard
```bash
# Start the web monitoring console on http://localhost:8080
python edge_app/dashboard.py --port 8080

# Push an estimated GPS coordinate manually or from the localization loop
python edge_app/send_coord.py 25.04345 121.53460
```
