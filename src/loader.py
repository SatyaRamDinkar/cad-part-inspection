"""Dataset discovery and loading utilities for CAD-to-Real part inspection."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class PartInfo:
    """Metadata for a single part from the JSON mapping."""

    name: str
    stencil_value: int


@dataclass
class TestCase:
    """Container for a single CAD/Mask/JSON test case and its real images."""

    case_name: str
    cad_path: Path
    mask_path: Path
    json_path: Path
    real_paths: List[Path]


def discover_test_cases(data_dir: Path) -> List[TestCase]:
    """Discover all valid test cases in `data_dir` and its immediate subdirectories."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    candidate_dirs = [data_dir] + sorted(p for p in data_dir.iterdir() if p.is_dir())
    cases: List[TestCase] = []

    for folder in candidate_dirs:
        cad_path = folder / "FG_00.png"
        mask_path = folder / "Mask_00_00.bmp"
        json_path = folder / "0000.json"
        real_paths = sorted(folder.glob("BG_00*.png"))

        if cad_path.exists() and mask_path.exists() and json_path.exists() and real_paths:
            case_name = "TestCase1" if folder == data_dir else folder.name
            cases.append(
                TestCase(
                    case_name=case_name,
                    cad_path=cad_path,
                    mask_path=mask_path,
                    json_path=json_path,
                    real_paths=real_paths,
                )
            )

    if not cases:
        raise FileNotFoundError(
            f"No valid test cases (FG_00.png, Mask_00_00.bmp, 0000.json, BG_00*.png) found in {data_dir}"
        )
    return cases


def load_part_map(json_path: Path) -> List[PartInfo]:
    """Load part names and stencil pixel values from `0000.json`."""
    with open(json_path, "r", encoding="utf-8") as f:
        raw: Dict[str, List[dict]] = json.load(f)

    if not raw:
        raise ValueError(f"Empty JSON file: {json_path}")

    # Use the first key's list (handles mismatched keys like '0000_00.bmp' vs 'Mask_00_00.bmp')
    entries = next(iter(raw.values()))
    parts: List[PartInfo] = []
    for entry in entries:
        name = str(entry.get("Name", "")).strip()
        stencil = int(entry.get("StencilValue", -1))
        if name and stencil >= 0:
            parts.append(PartInfo(name=name, stencil_value=stencil))
    return parts


def load_images(
    cad_path: Path, mask_path: Path, real_path: Path
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load CAD (BGR), Mask (2D uint8), and Real (BGR) images."""
    cad_img = cv2.imread(str(cad_path), cv2.IMREAD_COLOR)
    if cad_img is None:
        raise IOError(f"Failed to load CAD image: {cad_path}")

    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask_raw is None:
        raise IOError(f"Failed to load Mask image: {mask_path}")
    mask_img = mask_raw.max(axis=2) if mask_raw.ndim == 3 else mask_raw

    real_img = cv2.imread(str(real_path), cv2.IMREAD_COLOR)
    if real_img is None:
        raise IOError(f"Failed to load Real image: {real_path}")

    return cad_img, mask_img, real_img
