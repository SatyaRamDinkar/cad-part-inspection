"""Problem Statement 2: Location and dimension verification against CAD masks."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from src.matcher import PartMatchResult

MAX_CENTROID_OFFSET_PX: float = 15.0
MAX_DIM_DEVIATION_PCT: float = 20.0


@dataclass
class GeometryCheckResult:
    """Location and dimension comparison for a PRESENT part."""

    name: str
    stencil_value: int
    centroid_offset_px: float
    width_diff_pct: float
    height_diff_pct: float
    geometry_status: str  # "OK", "MISALIGNED", "DIM_MISMATCH", or "SKIPPED"


def check_part_geometry(
    mask_img: np.ndarray,
    real_img: np.ndarray,
    H: Optional[np.ndarray],
    match_results: List[PartMatchResult],
) -> List[GeometryCheckResult]:
    """Compare location (centroid) and dimensions (width/height) of PRESENT parts."""
    if H is None:
        return []

    h_real, w_real = real_img.shape[:2]
    warped_mask = cv2.warpPerspective(mask_img, H, (w_real, h_real), flags=cv2.INTER_NEAREST)
    real_gray = cv2.cvtColor(real_img, cv2.COLOR_BGR2GRAY)
    results: List[GeometryCheckResult] = []

    for res in match_results:
        if res.status != "PRESENT":
            continue

        part_w_mask = (warped_mask == res.stencil_value).astype(np.uint8)
        ys, xs = np.where(part_w_mask > 0)
        if len(xs) == 0:
            continue

        cad_cx, cad_cy = float(xs.mean()), float(ys.mean())
        cad_w = float(xs.max() - xs.min() + 1)
        cad_h = float(ys.max() - ys.min() + 1)

        pad = 15
        x1 = max(0, int(xs.min()) - pad)
        y1 = max(0, int(ys.min()) - pad)
        x2 = min(w_real, int(xs.max()) + pad + 1)
        y2 = min(h_real, int(ys.max()) + pad + 1)

        crop = real_gray[y1:y2, x1:x2]
        edges = cv2.Canny(cv2.GaussianBlur(crop, (5, 5), 0), 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            results.append(
                GeometryCheckResult(res.name, res.stencil_value, 0.0, 0.0, 0.0, "SKIPPED")
            )
            continue

        largest = max(contours, key=cv2.contourArea)
        rx, ry, rw, rh = cv2.boundingRect(largest)
        real_cx = x1 + rx + rw / 2.0
        real_cy = y1 + ry + rh / 2.0

        offset_px = float(np.hypot(real_cx - cad_cx, real_cy - cad_cy))
        w_diff_pct = abs(rw - cad_w) / max(cad_w, 1.0) * 100.0
        h_diff_pct = abs(rh - cad_h) / max(cad_h, 1.0) * 100.0

        if offset_px > MAX_CENTROID_OFFSET_PX:
            geo_status = "MISALIGNED"
        elif max(w_diff_pct, h_diff_pct) > MAX_DIM_DEVIATION_PCT:
            geo_status = "DIM_MISMATCH"
        else:
            geo_status = "OK"

        results.append(
            GeometryCheckResult(
                name=res.name,
                stencil_value=res.stencil_value,
                centroid_offset_px=round(offset_px, 2),
                width_diff_pct=round(w_diff_pct, 2),
                height_diff_pct=round(h_diff_pct, 2),
                geometry_status=geo_status,
            )
        )

    return results


def save_geometry_summary(
    output_dir: Path, prefix: str, geo_results: List[GeometryCheckResult]
) -> Path:
    """Save Problem Statement 2 geometry check results to CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{prefix}_geometry.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["part_name", "pixel_value", "centroid_offset_px", "width_diff_pct", "height_diff_pct", "geometry_status"]
        )
        for g in geo_results:
            writer.writerow(
                [g.name, g.stencil_value, g.centroid_offset_px, g.width_diff_pct, g.height_diff_pct, g.geometry_status]
            )
    return csv_path
