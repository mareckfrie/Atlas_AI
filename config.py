"""
Central configuration loader for "Taipei Edge GeoGuessr".

Reads all project parameters from `config.yaml` at the project root.
Uses `PyYAML` when available and falls back to a lightweight Python standard
library YAML parser so it can be imported on both `pc_pipeline/` and the
Qualcomm Arduino UNO Q (`edge_app/`) even without external YAML packages.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"
CONFIG_PATH: Path = DEFAULT_CONFIG_PATH
RAW_CONFIG: Dict[str, Any] = {}


def _strip_yaml_comment(line: str) -> str:
    """Removes trailing `#` comments outside single- or double-quoted strings."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _split_inline_items(inner: str) -> List[str]:
    """Splits comma-separated inline YAML list items respecting quotes."""
    items: List[str] = []
    buf: List[str] = []
    in_single = False
    in_double = False
    for ch in inner:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "," and not in_single and not in_double:
            items.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _parse_yaml_scalar(value: str) -> Any:
    """Parses a scalar or inline list value from YAML without external dependencies."""
    text = value.strip()
    if not text or text in ("null", "Null", "NULL", "~"):
        return None
    if text in ("true", "True", "TRUE"):
        return True
    if text in ("false", "False", "FALSE"):
        return False

    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        return text[1:-1]

    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part) for part in _split_inline_items(inner)]

    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _parse_yaml_stdlib(raw_text: str) -> Dict[str, Any]:
    """Minimal stdlib YAML parser supporting nested mappings, block lists, and scalars."""
    tokens: List[Tuple[int, str]] = []
    for raw_line in raw_text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" ")))

    def parse_block(start: int, expected_indent: int) -> Tuple[Any, int]:
        if start >= len(tokens):
            return {}, start
        if tokens[start][1].startswith("- "):
            items: List[Any] = []
            idx = start
            while idx < len(tokens) and tokens[idx][0] == expected_indent and tokens[idx][1].startswith("- "):
                item_text = tokens[idx][1][2:].strip()
                items.append(_parse_yaml_scalar(item_text))
                idx += 1
            return items, idx

        mapping: Dict[str, Any] = {}
        idx = start
        while idx < len(tokens):
            indent, content = tokens[idx]
            if indent < expected_indent:
                break
            if indent > expected_indent:
                raise ValueError(f"Unexpected YAML indentation near: {content!r}")
            if ":" not in content:
                raise ValueError(f"Expected 'key: value' in YAML near: {content!r}")
            key_raw, _, val_raw = content.partition(":")
            key = key_raw.strip().strip("'\"")
            val_text = val_raw.strip()
            idx += 1
            if val_text == "":
                if idx < len(tokens) and tokens[idx][0] > indent:
                    nested, idx = parse_block(idx, tokens[idx][0])
                    mapping[key] = nested
                else:
                    mapping[key] = {}
            else:
                mapping[key] = _parse_yaml_scalar(val_text)
        return mapping, idx

    if not tokens:
        return {}
    parsed, _ = parse_block(0, tokens[0][0])
    if not isinstance(parsed, dict):
        raise ValueError("Top-level YAML config must be a mapping.")
    return parsed


def load_yaml_file(path: Path) -> Dict[str, Any]:
    """Loads a YAML mapping from `path` using PyYAML if installed, else stdlib fallback."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
    except ImportError:
        data = _parse_yaml_stdlib(text)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in YAML config: {path}")
    return data


def _resolve_path(raw_path: str) -> Path:
    """Resolves a configured path relative to `PROJECT_ROOT` unless already absolute."""
    p = Path(raw_path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _apply_config(data: Dict[str, Any], config_path: Path) -> None:
    """Populates module-level configuration attributes from the parsed YAML mapping."""
    global CONFIG_PATH, RAW_CONFIG
    global DATA_DIR, RAW_PANOS_DIR, SLICED_DIR, METADATA_PATH
    global EDGE_APP_DIR, EDGE_MODELS_DIR, EDGE_DATA_DIR
    global ONNX_MODEL_FP32_PATH, ONNX_MODEL_INT8_PATH, VECTOR_DB_PATH
    global DEFAULT_BBOX, DEFAULT_BBOX_STR, TAIPEI_FULL_BBOX
    global MAPILLARY_API_IMAGES_URL, MAX_TILE_AREA_SQ_DEG, MAPILLARY_PAGE_LIMIT
    global CARDINAL_HEADINGS_DEG, HEADING_LABELS, PERSPECTIVE_FOV_DEG, SLICE_OUTPUT_SIZE
    global COSPLACE_HUB_REPO, COSPLACE_BACKBONE, EMBEDDING_DIM
    global IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_SIZE
    global IMAGENET_MEAN, IMAGENET_STD, ONNX_OPSET_VERSION
    global DEFAULT_CAMERA_INDEX, DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT, TOP_K_RESULTS

    CONFIG_PATH = config_path
    RAW_CONFIG = data

    paths_cfg = data.get("paths", {})
    geo_cfg = data.get("geo", {})
    pano_cfg = data.get("panorama", {})
    model_cfg = data.get("model", {})
    edge_cfg = data.get("edge", {})

    # 1. Project Paths
    DATA_DIR = _resolve_path(str(paths_cfg.get("data_dir", "data")))
    RAW_PANOS_DIR = _resolve_path(str(paths_cfg.get("raw_panos_dir", "data/raw_panos")))
    SLICED_DIR = _resolve_path(str(paths_cfg.get("sliced_dir", "data/sliced")))
    METADATA_PATH = _resolve_path(str(paths_cfg.get("metadata_path", "data/metadata.json")))

    EDGE_APP_DIR = _resolve_path(str(paths_cfg.get("edge_app_dir", "edge_app")))
    EDGE_MODELS_DIR = _resolve_path(str(paths_cfg.get("edge_models_dir", "edge_app/models")))
    EDGE_DATA_DIR = _resolve_path(str(paths_cfg.get("edge_data_dir", "edge_app/data")))

    ONNX_MODEL_FP32_PATH = _resolve_path(
        str(paths_cfg.get("onnx_model_fp32", "edge_app/models/cosplace_r18.onnx"))
    )
    ONNX_MODEL_INT8_PATH = _resolve_path(
        str(paths_cfg.get("onnx_model_int8", "edge_app/models/cosplace_r18_int8.onnx"))
    )
    VECTOR_DB_PATH = _resolve_path(
        str(paths_cfg.get("vector_db", "edge_app/data/taipei_db.npz"))
    )

    # 2. Geographic Parameters
    raw_default_bbox = geo_cfg.get("default_bbox", [121.530, 25.040, 121.538, 25.046])
    DEFAULT_BBOX = tuple(float(v) for v in raw_default_bbox)  # type: ignore[assignment]
    DEFAULT_BBOX_STR = ",".join(str(v) for v in raw_default_bbox)

    raw_full_bbox = geo_cfg.get("taipei_full_bbox", [121.455, 24.960, 121.620, 25.150])
    TAIPEI_FULL_BBOX = tuple(float(v) for v in raw_full_bbox)  # type: ignore[assignment]

    MAPILLARY_API_IMAGES_URL = str(
        geo_cfg.get("mapillary_api_images_url", "https://graph.mapillary.com/images")
    )
    MAX_TILE_AREA_SQ_DEG = float(geo_cfg.get("max_tile_area_sq_deg", 0.0064))
    MAPILLARY_PAGE_LIMIT = int(geo_cfg.get("mapillary_page_limit", 500))

    # 3. Panorama Projection & Perspective Slicing
    CARDINAL_HEADINGS_DEG = tuple(
        int(v) for v in pano_cfg.get("cardinal_headings_deg", [0, 90, 180, 270])
    )  # type: ignore[assignment]
    HEADING_LABELS = tuple(
        str(v)
        for v in pano_cfg.get(
            "heading_labels",
            ["0° (North)", "90° (East)", "180° (South)", "270° (West)"],
        )
    )  # type: ignore[assignment]
    PERSPECTIVE_FOV_DEG = float(pano_cfg.get("perspective_fov_deg", 90.0))
    SLICE_OUTPUT_SIZE = int(pano_cfg.get("slice_output_size", 512))

    # 4. Model & Inference Parameters
    COSPLACE_HUB_REPO = str(model_cfg.get("cosplace_hub_repo", "gmberton/cosplace"))
    COSPLACE_BACKBONE = str(model_cfg.get("cosplace_backbone", "ResNet18"))
    EMBEDDING_DIM = int(model_cfg.get("embedding_dim", 512))

    IMAGE_WIDTH = int(model_cfg.get("image_width", 224))
    IMAGE_HEIGHT = int(model_cfg.get("image_height", 224))
    IMAGE_SIZE = (IMAGE_WIDTH, IMAGE_HEIGHT)

    IMAGENET_MEAN = tuple(
        float(v) for v in model_cfg.get("imagenet_mean", [0.485, 0.456, 0.406])
    )  # type: ignore[assignment]
    IMAGENET_STD = tuple(
        float(v) for v in model_cfg.get("imagenet_std", [0.229, 0.224, 0.225])
    )  # type: ignore[assignment]
    ONNX_OPSET_VERSION = int(model_cfg.get("onnx_opset_version", 17))

    # 5. Camera & Matching Defaults for Edge App
    DEFAULT_CAMERA_INDEX = int(edge_cfg.get("default_camera_index", 0))
    DEFAULT_CAMERA_WIDTH = int(edge_cfg.get("default_camera_width", 1280))
    DEFAULT_CAMERA_HEIGHT = int(edge_cfg.get("default_camera_height", 720))
    TOP_K_RESULTS = int(edge_cfg.get("top_k_results", 3))


def reload_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Loads (or reloads) configuration from `config_path` (or `ATLAS_CONFIG_PATH` / `config.yaml`)."""
    env_override = os.getenv("ATLAS_CONFIG_PATH", "").strip()
    if config_path is not None:
        target = Path(config_path)
        if not target.is_absolute():
            target = (Path.cwd() / target).resolve()
    elif env_override:
        target = Path(env_override)
        if not target.is_absolute():
            target = (PROJECT_ROOT / target).resolve()
    else:
        target = DEFAULT_CONFIG_PATH

    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")

    data = load_yaml_file(target)
    _apply_config(data, target)
    return data


def apply_cli_config_override(argv: Optional[Sequence[str]] = None) -> None:
    """Pre-parses `--config <path>` before building a script's full ArgumentParser."""
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    pre_args, _ = pre_parser.parse_known_args(argv)
    if pre_args.config is not None:
        reload_config(pre_args.config)


# Typed declarations populated immediately by `reload_config()` below
DATA_DIR: Path
RAW_PANOS_DIR: Path
SLICED_DIR: Path
METADATA_PATH: Path
EDGE_APP_DIR: Path
EDGE_MODELS_DIR: Path
EDGE_DATA_DIR: Path
ONNX_MODEL_FP32_PATH: Path
ONNX_MODEL_INT8_PATH: Path
VECTOR_DB_PATH: Path
DEFAULT_BBOX: Tuple[float, float, float, float]
DEFAULT_BBOX_STR: str
TAIPEI_FULL_BBOX: Tuple[float, float, float, float]
MAPILLARY_API_IMAGES_URL: str
MAX_TILE_AREA_SQ_DEG: float
MAPILLARY_PAGE_LIMIT: int
CARDINAL_HEADINGS_DEG: Tuple[int, ...]
HEADING_LABELS: Tuple[str, ...]
PERSPECTIVE_FOV_DEG: float
SLICE_OUTPUT_SIZE: int
COSPLACE_HUB_REPO: str
COSPLACE_BACKBONE: str
EMBEDDING_DIM: int
IMAGE_WIDTH: int
IMAGE_HEIGHT: int
IMAGE_SIZE: Tuple[int, int]
IMAGENET_MEAN: Tuple[float, float, float]
IMAGENET_STD: Tuple[float, float, float]
ONNX_OPSET_VERSION: int
DEFAULT_CAMERA_INDEX: int
DEFAULT_CAMERA_WIDTH: int
DEFAULT_CAMERA_HEIGHT: int
TOP_K_RESULTS: int

reload_config()
