"""
Zentrale Projektkonfiguration für „Taipei Edge GeoGuessr“.

WICHTIG:
Diese Datei verwendet ausschließlich die Python-Standardbibliothek, damit sie
sowohl in `pc_pipeline/` als auch optional auf dem Qualcomm Arduino UNO Q in
`edge_app/` ohne externe Zusatzpakete importiert werden kann.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

# ============================================================================
# 1. Projektpfade
# ============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent

# PC-Pipeline Datenverzeichnisse (bleiben auf dem Entwicklungs-PC)
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_PANOS_DIR: Path = DATA_DIR / "raw_panos"
SLICED_DIR: Path = DATA_DIR / "sliced"
METADATA_PATH: Path = DATA_DIR / "metadata.json"

# Edge-App Zielverzeichnisse (werden auf den Arduino UNO Q kopiert)
EDGE_APP_DIR: Path = PROJECT_ROOT / "edge_app"
EDGE_MODELS_DIR: Path = EDGE_APP_DIR / "models"
EDGE_DATA_DIR: Path = EDGE_APP_DIR / "data"

ONNX_MODEL_FP32_PATH: Path = EDGE_MODELS_DIR / "cosplace_r18.onnx"
ONNX_MODEL_INT8_PATH: Path = EDGE_MODELS_DIR / "cosplace_r18_int8.onnx"
VECTOR_DB_PATH: Path = EDGE_DATA_DIR / "taipei_db.npz"

# ============================================================================
# 2. Geografische Parameter (Taipeh, Taiwan)
# Format: (min_lon, min_lat, max_lon, max_lat) in Dezimalgrad (WGS84)
# ============================================================================
# Kompakte Standard-Test-Bounding-Box im Zentrum von Taipeh
# (Bereich rund um Taipei Tech / Huashan 1914 Creative Park / Zhongxiao Xinsheng)
DEFAULT_BBOX: Tuple[float, float, float, float] = (
    121.530,
    25.040,
    121.538,
    25.046,
)
DEFAULT_BBOX_STR: str = "121.530,25.040,121.538,25.046"

# Erweiterte Bounding-Box für das gesamte Stadtgebiet von Taipeh (für Skalierung)
TAIPEI_FULL_BBOX: Tuple[float, float, float, float] = (
    121.455,
    24.960,
    121.620,
    25.150,
)

# Mapillary Graph API v4 erlaubt pro Request maximal < 0.01 Quadratgrad Fläche.
# Mit 0.0064 Quadratgrad (z. B. 0.08° x 0.08°) bleiben wir sicher unter dem Limit.
MAPILLARY_API_IMAGES_URL: str = "https://graph.mapillary.com/images"
MAX_TILE_AREA_SQ_DEG: float = 0.0064
MAPILLARY_PAGE_LIMIT: int = 500

# ============================================================================
# 3. Panorama-Projektion & Perspektiv-Slicing
# ============================================================================
# Vier kardinale Himmelsrichtungen im Uhrzeigersinn (Nord, Ost, Süd, West)
CARDINAL_HEADINGS_DEG: Tuple[int, int, int, int] = (0, 90, 180, 270)
HEADING_LABELS: Tuple[str, str, str, str] = (
    "0° (Nord)",
    "90° (Ost)",
    "180° (Süd)",
    "270° (West)",
)

# Horizontales Sichtfeld (FOV) pro Perspektiv-Ausschnitt in Grad
PERSPECTIVE_FOV_DEG: float = 90.0

# Auflösung der zwischengespeicherten Perspektiv-Crops in data/sliced/
SLICE_OUTPUT_SIZE: int = 512

# ============================================================================
# 4. Modell- & Inferenz-Parameter (CosPlace ResNet-18)
# ============================================================================
COSPLACE_HUB_REPO: str = "gmberton/cosplace"
COSPLACE_BACKBONE: str = "ResNet18"
EMBEDDING_DIM: int = 512

# Eingabeauflösung des neuronalen Netzes (Breite, Höhe)
IMAGE_WIDTH: int = 224
IMAGE_HEIGHT: int = 224
IMAGE_SIZE: Tuple[int, int] = (IMAGE_WIDTH, IMAGE_HEIGHT)

# Standard ImageNet RGB-Normalisierung (für CosPlace zwingend erforderlich)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# ONNX Export Opset-Version (kompatibel mit aktuellen x86- und ARM64-Builds)
ONNX_OPSET_VERSION: int = 17

# ============================================================================
# 5. Kamera- & Matching-Standardwerte für Edge-App
# ============================================================================
DEFAULT_CAMERA_INDEX: int = 0
DEFAULT_CAMERA_WIDTH: int = 1280
DEFAULT_CAMERA_HEIGHT: int = 720
TOP_K_RESULTS: int = 3
