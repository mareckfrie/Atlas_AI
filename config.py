"""
Central project configuration for "Taipei Edge GeoGuessr".

IMPORTANT:
This file uses only the Python standard library so that it can be imported
both in `pc_pipeline/` and optionally on the Qualcomm Arduino UNO Q in
`edge_app/` without any external packages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

# ============================================================================
# 1. Project Paths
# ============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent

# PC pipeline data directories (stay on the development PC)
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_PANOS_DIR: Path = DATA_DIR / "raw_panos"
SLICED_DIR: Path = DATA_DIR / "sliced"
METADATA_PATH: Path = DATA_DIR / "metadata.json"

# Edge app target directories (copied to the Arduino UNO Q)
EDGE_APP_DIR: Path = PROJECT_ROOT / "edge_app"
EDGE_MODELS_DIR: Path = EDGE_APP_DIR / "models"
EDGE_DATA_DIR: Path = EDGE_APP_DIR / "data"

ONNX_MODEL_FP32_PATH: Path = EDGE_MODELS_DIR / "cosplace_r18.onnx"
ONNX_MODEL_INT8_PATH: Path = EDGE_MODELS_DIR / "cosplace_r18_int8.onnx"
VECTOR_DB_PATH: Path = EDGE_DATA_DIR / "taipei_db.npz"

# ============================================================================
# 2. Geographic Parameters (Taipei, Taiwan)
# Format: (min_lon, min_lat, max_lon, max_lat) in decimal degrees (WGS84)
# ============================================================================
# Compact default test bounding box in central Taipei
# (Area around Taipei Tech / Huashan 1914 Creative Park / Zhongxiao Xinsheng)
DEFAULT_BBOX: Tuple[float, float, float, float] = (
    121.530,
    25.040,
    121.538,
    25.046,
)
DEFAULT_BBOX_STR: str = "121.530,25.040,121.538,25.046"

# Extended bounding box covering all of Taipei City (for scaling up)
TAIPEI_FULL_BBOX: Tuple[float, float, float, float] = (
    121.455,
    24.960,
    121.620,
    25.150,
)

# Mapillary Graph API v4 allows at most < 0.01 sq degrees per request.
# With 0.0064 sq degrees (e.g., 0.08° x 0.08°), we stay safely below the limit.
MAPILLARY_API_IMAGES_URL: str = "https://graph.mapillary.com/images"
MAX_TILE_AREA_SQ_DEG: float = 0.0064
MAPILLARY_PAGE_LIMIT: int = 500

# ============================================================================
# 3. Panorama Projection & Perspective Slicing
# ============================================================================
# Four cardinal directions clockwise (North, East, South, West)
CARDINAL_HEADINGS_DEG: Tuple[int, int, int, int] = (0, 90, 180, 270)
HEADING_LABELS: Tuple[str, str, str, str] = (
    "0° (North)",
    "90° (East)",
    "180° (South)",
    "270° (West)",
)

# Horizontal field of view (FOV) per perspective crop in degrees
PERSPECTIVE_FOV_DEG: float = 90.0

# Resolution of intermediate perspective crops in data/sliced/
SLICE_OUTPUT_SIZE: int = 512

# ============================================================================
# 4. Model & Inference Parameters (CosPlace ResNet-18)
# ============================================================================
COSPLACE_HUB_REPO: str = "gmberton/cosplace"
COSPLACE_BACKBONE: str = "ResNet18"
EMBEDDING_DIM: int = 512

# Input resolution of the neural network (width, height)
IMAGE_WIDTH: int = 224
IMAGE_HEIGHT: int = 224
IMAGE_SIZE: Tuple[int, int] = (IMAGE_WIDTH, IMAGE_HEIGHT)

# Standard ImageNet RGB normalization (required for CosPlace)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# ONNX export opset version (compatible with current x86 and ARM64 builds)
ONNX_OPSET_VERSION: int = 17

# ============================================================================
# 5. Camera & Matching Defaults for Edge App
# ============================================================================
DEFAULT_CAMERA_INDEX: int = 0
DEFAULT_CAMERA_WIDTH: int = 1280
DEFAULT_CAMERA_HEIGHT: int = 720
TOP_K_RESULTS: int = 3
