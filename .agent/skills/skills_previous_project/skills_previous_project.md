---
name: edge-vpr-geoguessr
description: Engineering playbook and architecture standards for restarting and building an offline Edge Visual Place Recognition (VPR) system targeting the Qualcomm Arduino UNO Q.
---

# Edge Visual Place Recognition (VPR) Skill

Use this skill when rebuilding or extending the offline Edge GeoGuessr / Atlas AI project from scratch.

## 1. Strict Architecture Rules
- **Two-part split:**
  1. `pc_pipeline/` (Offline prep on PC): May use `torch`, `torchvision`, `onnx`, `requests`, `pillow`, `python-dotenv`, `opencv-python`, `numpy`.
  2. `edge_app/` (Live inference on Arduino UNO Q): **NEVER** import `torch`, `torchvision`, `onnx`, `requests`, or `.env` loaders. Use **only** `onnxruntime`, `opencv-python` (or `opencv-python-headless`), and `numpy`.
- **Single source of truth for paths & hyperparameters:** Keep `config.py` (or `config.yaml` + stdlib loader) at the project root, and ensure `edge_app/locate.py` keeps matching stdlib fallback defaults and relative paths (`edge_app/models/*.onnx`, `edge_app/data/*.npz`).

## 2. Model Export & Quantization Standards (CosPlace ResNet-18)
- **Model:** `torch.hub.load("gmberton/cosplace", "get_trained_model", backbone="ResNet18", fc_output_dim=512)` with `224x224` RGB center-cropped input and ImageNet normalization (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
- **Mandatory `GeM` ONNX patch:** Before calling `torch.onnx.export`, replace `GeM.forward` in-memory from `F.avg_pool2d(..., (x.size(-2), x.size(-1)))` to static `torch.mean(x.clamp(min=self.eps).pow(self.p), dim=(-2, -1), keepdim=True).pow(1.0 / self.p)` so the exporter emits `ReduceMean` instead of failing with `SymbolicValueError`.
- **Single-file ONNX export:** Pass `dynamo=False` (when supported by the installed PyTorch version) and `opset_version=17` so weights are embedded in one `.onnx` file.
- **Validation:** Always verify PyTorch vs. ONNX cosine similarity (`~1.0000`) and test the dynamically quantized INT8 model (`cosplace_r18_int8.onnx`) on `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])`, falling back to `op_types_to_quantize=["MatMul", "Gemm"]` if `ConvInteger` is unsupported.

## 3. Data & Matching Conventions
- **Mapillary Graph API v4:**
  - Always tile bounding boxes below `0.01 sq deg` (use `<= 0.0064 sq deg`) and paginate via `paging.next`.
  - Prefer `computed_geometry` and `computed_compass_angle`; parse GeoJSON as `[lon, lat]`.
  - Support `--min-distance-m` Haversine deduplication before downloading large areas.
- **Equirectangular Slicing:**
  - Pad panorama horizontally by 1 pixel (`mode="wrap"`) before `cv2.remap` so `+-180°` seams interpolate cleanly.
  - Extract 4 cardinal `90°` FOV views using `relative_yaw = (target_heading - compass_angle) % 360`.
- **Database & Matching:**
  - Store `(N, 4, 512)` L2-normalized embeddings as `float16` in `.npz` (`lats`, `lons`, `ids`).
  - Match queries across all 4 cyclic rotations `(0,1,2,3)`, `(1,2,3,0)`, `(2,3,0,1)`, `(3,0,1,2)` using a single vectorized matrix multiplication.

## 4. Testing & Deployment Checklist
- **No data-leakage evaluation:** Never rely solely on `data/sliced/<id>` to claim localization accuracy; validate with unseen photos (live camera, smartphone `.jpg`, or Street View crops) or leave-one-out neighbor evaluation.
- **Image decoding hygiene:** Decode with `np.fromfile` + `cv2.imdecode` (safe for non-ASCII Windows paths). Reject/convert `.heic` files (OpenCV cannot decode `ftypheic`).
- **Arduino UNO Q deployment:** Copy only `requirements_edge.txt`, `config.py` (and `config.yaml` if used), and `edge_app/` (`locate.py`, `models/*.onnx`, `data/*.npz`). Ignore Docker `172.17-20.0.1` interfaces when finding the board's IP via `hostname -I`, and use `--headless` over SSH.
