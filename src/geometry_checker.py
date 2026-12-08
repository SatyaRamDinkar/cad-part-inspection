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


def _edge_magnitude(gray: np.ndarray) -> np.ndarray:
    """Compute smoothed Sobel gradient magnitude map."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def check_part_geometry(
    cad_img: np.ndarray,
    mask_img: np.ndarray,
    real_img: np.ndarray,
    H: Optional[np.ndarray],
    match_results: List[PartMatchResult],
) -> List[GeometryCheckResult]:
    """Compare location (via template-matched offset) and dimensions of PRESENT parts."""
    if H is None:
        return []

    h_real, w_real = real_img.shape[:2]
    warped_cad = cv2.warpPerspective(cad_img, H, (w_real, h_real))
    warped_mask = cv2.warpPerspective(mask_img, H, (w_real, h_real), flags=cv2.INTER_NEAREST)

    edge_cad = _edge_magnitude(cv2.cvtColor(warped_cad, cv2.COLOR_BGR2GRAY))
    edge_real = _edge_magnitude(cv2.cvtColor(real_img, cv2.COLOR_BGR2GRAY))
    real_gray = cv2.cvtColor(real_img, cv2.COLOR_BGR2GRAY)
    results: List[GeometryCheckResult] = []

    for res in match_results:
        if res.status != "PRESENT":
            continue

        part_w_mask = (warped_mask == res.stencil_value).astype(np.uint8)
        pm_dil = cv2.dilate(part_w_mask, np.ones((9, 9), np.uint8))
        ys, xs = np.where(pm_dil > 0)
        if len(xs) == 0:
            continue

        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        cad_w = float(x2 - x1)
        cad_h = float(y2 - y1)

        # 1. Measure location offset via local edge template matching (+-20 px window)
        pad = 20
        sx1 = max(0, x1 - pad)
        sy1 = max(0, y1 - pad)
        sx2 = min(w_real, x2 + pad)
        sy2 = min(h_real, y2 + pad)

        tmpl = edge_cad[y1:y2, x1:x2] * pm_dil[y1:y2, x1:x2]
        search = edge_real[sy1:sy2, sx1:sx2]
        if search.shape[0] > tmpl.shape[0] and search.shape[1] > tmpl.shape[1]:
            match_res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
            _, _, _, max_loc = cv2.minMaxLoc(match_res)
            dx = (sx1 + max_loc[0]) - x1
            dy = (sy1 + max_loc[1]) - y1
            offset_px = float(np.hypot(dx, dy))
        else:
            dx, dy = 0, 0
            offset_px = 0.0

        # 2. Measure real part dimensions around the aligned location
        rx1 = max(0, min(w_real - 1, x1 + dx))
        ry1 = max(0, min(h_real - 1, y1 + dy))
        rx2 = max(rx1 + 1, min(w_real, x2 + dx))
        ry2 = max(ry1 + 1, min(h_real, y2 + dy))

        crop = real_gray[ry1:ry2, rx1:rx2]
        mask_crop = cv2.resize(
            pm_dil[y1:y2, x1:x2], (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_NEAREST
        )
        edges = cv2.Canny(cv2.GaussianBlur(crop, (5, 5), 0), 40, 120) * mask_crop
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        ey, ex = np.where(closed > 0)

        if len(ex) < 10:
            results.append(
                GeometryCheckResult(res.name, res.stencil_value, round(offset_px, 2), 0.0, 0.0, "SKIPPED")
            )
            continue

        rw = float(ex.max() - ex.min() + 1)
        rh = float(ey.max() - ey.min() + 1)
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
