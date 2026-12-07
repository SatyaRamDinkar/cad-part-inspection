"""CAD-to-Real alignment and per-part presence verification."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.loader import PartInfo

# Tunable configuration constants
MATCH_THRESHOLD: float = 0.30
UNCERTAIN_MARGIN: float = 0.05
MIN_PART_PIXELS: int = 100
SIFT_RATIO_THRESH: float = 0.75
RANSAC_REPROJ_THRESH: float = 5.0
MIN_HOMOGRAPHY_INLIERS: int = 10


@dataclass
class PartMatchResult:
    """Verification result for a single part."""

    name: str
    stencil_value: int
    status: str  # "PRESENT", "ABSENT", or "UNCERTAIN"
    score: float
    cad_pixels: int
    reason: str = ""


def compute_cad_to_real_homography(
    cad_img: np.ndarray, mask_img: np.ndarray, real_img: np.ndarray
) -> Tuple[Optional[np.ndarray], int]:
    """Estimate homography H mapping CAD coordinates to Real image coordinates."""
    cad_gray = cv2.cvtColor(cad_img, cv2.COLOR_BGR2GRAY)
    real_gray = cv2.cvtColor(real_img, cv2.COLOR_BGR2GRAY)

    fg_mask = (mask_img > 0).astype(np.uint8) * 255
    sift = cv2.SIFT_create(nfeatures=4000)
    kp_cad, des_cad = sift.detectAndCompute(cad_gray, fg_mask)
    kp_real, des_real = sift.detectAndCompute(real_gray, None)

    if des_cad is None or des_real is None or len(kp_cad) < 4 or len(kp_real) < 4:
        return None, 0

    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = bf.knnMatch(des_cad, des_real, k=2)

    good_matches = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < SIFT_RATIO_THRESH * n.distance:
                good_matches.append(m)

    if len(good_matches) < MIN_HOMOGRAPHY_INLIERS:
        return None, len(good_matches)

    src_pts = np.float32([kp_cad[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_real[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, RANSAC_REPROJ_THRESH)
    inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    if H is None or inliers < MIN_HOMOGRAPHY_INLIERS:
        return None, inliers
    return H, inliers


def _normalized_cross_correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Compute masked normalized cross-correlation in [0, 1]."""
    valid = mask > 0
    if np.count_nonzero(valid) < 10:
        return 0.0
    va = a[valid].astype(np.float32)
    vb = b[valid].astype(np.float32)
    va -= va.mean()
    vb -= vb.mean()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-6:
        return 0.0
    ncc = float(np.dot(va, vb) / denom)
    return max(0.0, min(1.0, (ncc + 1.0) * 0.5))


def _gradient_similarity(cad_gray: np.ndarray, real_gray: np.ndarray, mask: np.ndarray) -> float:
    """Compute masked Sobel gradient magnitude correlation in [0, 1]."""
    gx_c = cv2.Sobel(cad_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_c = cv2.Sobel(cad_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_c = cv2.magnitude(gx_c, gy_c)

    gx_r = cv2.Sobel(real_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(real_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_r = cv2.magnitude(gx_r, gy_r)

    return _normalized_cross_correlation(mag_c, mag_r, mask)


def verify_parts(
    cad_img: np.ndarray,
    mask_img: np.ndarray,
    real_img: np.ndarray,
    parts: List[PartInfo],
    H: Optional[np.ndarray],
    match_threshold: float = MATCH_THRESHOLD,
    uncertain_margin: float = UNCERTAIN_MARGIN,
) -> List[PartMatchResult]:
    """Verify presence of each part in `real_img` using homography `H`."""
    if H is None:
        return [
            PartMatchResult(
                name=p.name,
                stencil_value=p.stencil_value,
                status="UNCERTAIN",
                score=0.0,
                cad_pixels=int(np.count_nonzero(mask_img == p.stencil_value)),
                reason="Homography alignment failed",
            )
            for p in parts
        ]

    h_real, w_real = real_img.shape[:2]
    warped_cad = cv2.warpPerspective(cad_img, H, (w_real, h_real))
    warped_mask = cv2.warpPerspective(mask_img, H, (w_real, h_real), flags=cv2.INTER_NEAREST)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    warped_cad_gray = clahe.apply(cv2.cvtColor(warped_cad, cv2.COLOR_BGR2GRAY))
    real_gray = clahe.apply(cv2.cvtColor(real_img, cv2.COLOR_BGR2GRAY))

    results: List[PartMatchResult] = []
    for part in parts:
        cad_pixels = int(np.count_nonzero(mask_img == part.stencil_value))
        if cad_pixels < MIN_PART_PIXELS:
            results.append(
                PartMatchResult(
                    name=part.name,
                    stencil_value=part.stencil_value,
                    status="UNCERTAIN",
                    score=0.0,
                    cad_pixels=cad_pixels,
                    reason="Occluded or too small in CAD mask",
                )
            )
            continue

        part_w_mask = (warped_mask == part.stencil_value).astype(np.uint8)
        ys, xs = np.where(part_w_mask > 0)
        if len(xs) < MIN_PART_PIXELS // 2:
            results.append(
                PartMatchResult(
                    name=part.name,
                    stencil_value=part.stencil_value,
                    status="UNCERTAIN",
                    score=0.0,
                    cad_pixels=cad_pixels,
                    reason="Projected region out of bounds or too small",
                )
            )
            continue

        pad = 10
        x1 = max(0, int(xs.min()) - pad)
        y1 = max(0, int(ys.min()) - pad)
        x2 = min(w_real, int(xs.max()) + pad + 1)
        y2 = min(h_real, int(ys.max()) + pad + 1)

        crop_cad = warped_cad_gray[y1:y2, x1:x2]
        crop_real = real_gray[y1:y2, x1:x2]
        crop_mask = part_w_mask[y1:y2, x1:x2]

        grad_score = _gradient_similarity(crop_cad, crop_real, crop_mask)
        ncc_score = _normalized_cross_correlation(crop_cad, crop_real, crop_mask)
        score = 0.65 * grad_score + 0.35 * ncc_score

        if score >= match_threshold + uncertain_margin:
            status = "PRESENT"
        elif score <= match_threshold - uncertain_margin:
            status = "ABSENT"
        else:
            status = "UNCERTAIN"

        results.append(
            PartMatchResult(
                name=part.name,
                stencil_value=part.stencil_value,
                status=status,
                score=round(score, 4),
                cad_pixels=cad_pixels,
            )
        )

    return results
