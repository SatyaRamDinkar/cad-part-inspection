"""Visualization and reporting utilities for part presence results."""

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.matcher import PartMatchResult

STATUS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "PRESENT": (0, 200, 0),      # Green (BGR)
    "ABSENT": (0, 0, 230),       # Red (BGR)
    "UNCERTAIN": (0, 200, 255),  # Yellow (BGR)
}


def _draw_annotations(
    image: np.ndarray,
    mask: np.ndarray,
    results: List[PartMatchResult],
    title: str,
    real_view: bool = False,
) -> np.ndarray:
    """Overlay part contours, labels, and a legend onto `image`."""
    annotated = image.copy()

    for res in results:
        if real_view and (
            res.status == "ABSENT" or (res.status == "UNCERTAIN" and res.score == 0.0)
        ):
            continue
        part_mask = (mask == res.stencil_value).astype(np.uint8)
        if np.count_nonzero(part_mask) == 0:
            continue

        color = STATUS_COLORS.get(res.status, (255, 255, 255))
        contours, _ = cv2.findContours(part_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated, contours, -1, color, thickness=3)

        ys, xs = np.where(part_mask > 0)
        cx, cy = int(xs.mean()), int(ys.mean())
        label = f"{res.name} ({res.score:.2f})"
        cv2.putText(
            annotated,
            label,
            (max(10, cx - 40), max(25, cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            thickness=3,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            label,
            (max(10, cx - 40), max(25, cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    # Legend banner (scaled to image width for readability on 4K images)
    legend_text = f"{title} | GREEN=PRESENT  RED=ABSENT  YELLOW=UNCERTAIN"
    font_scale = max(0.75, image.shape[1] / 2800.0)
    thickness = max(2, int(round(font_scale * 2)))
    (tw, th), _ = cv2.getTextSize(legend_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(annotated, (12, 12), (36 + tw, 34 + th), (20, 20, 20), -1)
    cv2.putText(
        annotated,
        legend_text,
        (24, 24 + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return annotated


def save_visual_outputs(
    output_dir: Path,
    prefix: str,
    cad_img: np.ndarray,
    mask_img: np.ndarray,
    real_img: np.ndarray,
    H: Optional[np.ndarray],
    results: List[PartMatchResult],
) -> Tuple[Path, Path]:
    """Save annotated CAD and Real images to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)

    cad_annotated = _draw_annotations(cad_img, mask_img, results, f"{prefix} - CAD")
    cad_out = output_dir / f"{prefix}_CAD_annotated.png"
    cv2.imwrite(str(cad_out), cad_annotated)

    if H is not None:
        h_real, w_real = real_img.shape[:2]
        warped_mask = cv2.warpPerspective(mask_img, H, (w_real, h_real), flags=cv2.INTER_NEAREST)
    else:
        warped_mask = np.zeros(real_img.shape[:2], dtype=np.uint8)

    real_annotated = _draw_annotations(
        real_img, warped_mask, results, f"{prefix} - Real", real_view=True
    )
    real_out = output_dir / f"{prefix}_Real_annotated.png"
    cv2.imwrite(str(real_out), real_annotated)

    return cad_out, real_out


def save_and_print_summary(
    output_dir: Path, prefix: str, results: List[PartMatchResult]
) -> Path:
    """Save results to CSV and print a formatted summary table."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{prefix}_summary.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["part_name", "pixel_value", "status", "match_score"])
        for r in results:
            writer.writerow([r.name, r.stencil_value, r.status, f"{r.score:.4f}"])

    counts = {
        "PRESENT": sum(1 for r in results if r.status == "PRESENT"),
        "ABSENT": sum(1 for r in results if r.status == "ABSENT"),
        "UNCERTAIN": sum(1 for r in results if r.status == "UNCERTAIN"),
    }
    print(f"\n=== Summary: {prefix} ===")
    print(
        f"Total: {len(results)} | PRESENT: {counts['PRESENT']} | "
        f"ABSENT: {counts['ABSENT']} | UNCERTAIN: {counts['UNCERTAIN']}"
    )
    print(f"{'Part Name':<42} {'Px':>4} {'Status':<10} {'Score':>7}")
    print("-" * 68)
    for r in results:
        print(f"{r.name:<42} {r.stencil_value:>4} {r.status:<10} {r.score:>7.4f}")

    return csv_path
