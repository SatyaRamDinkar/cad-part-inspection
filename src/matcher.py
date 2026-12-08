"""CAD-to-Real alignment and per-part presence verification."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.loader import PartInfo

# Tunable configuration constants
MATCH_THRESHOLD: float = 0.54
UNCERTAIN_MARGIN: float = 0.06
MIN_PART_PIXELS: int = 150
LOCAL_SEARCH_PAD_PX: int = 4
SIFT_RATIO_THRESH: float = 0.75
RANSAC_REPROJ_THRESH: float = 5.0
MIN_HOMOGRAPHY_INLIERS: int = 12


@dataclass
class PartMatchResult:
    """Verification result for a single part."""

    name: str
    stencil_value: int
    status: str  # "PRESENT", "ABSENT", or "UNCERTAIN"
    score: float
    cad_pixels: int
    reason: str = ""


def _edge_magnitude(img: np.ndarray) -> np.ndarray:
    """Compute smoothed Sobel gradient magnitude map."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _is_valid_homography(H: np.ndarray, mask_img: np.ndarray, real_shape: Tuple[int, int]) -> bool:
    """Check that homography H preserves assembly scale and orientation without collapsing."""
    ys, xs = np.where(mask_img > 0)
    if len(xs) == 0:
        return False
    x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    cad_area = (x2 - x1) * (y2 - y1)
    corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    warped_area = cv2.contourArea(warped.astype(np.float32))
    area_ratio = warped_area / max(cad_area, 1.0)
    h_r, w_r = real_shape
    in_bounds = np.all(
        (warped[:, 0] > -0.25 * w_r)
        & (warped[:, 0] < 1.25 * w_r)
        & (warped[:, 1] > -0.25 * h_r)
        & (warped[:, 1] < 1.25 * h_r)
    )
    return bool(in_bounds and 0.35 <= area_ratio <= 2.5)


def _try_sift_homography(
    cad_img: np.ndarray, mask_img: np.ndarray, real_img: np.ndarray
) -> Tuple[Optional[np.ndarray], int]:
    """Attempt SIFT + RANSAC homography and validate against geometric collapse."""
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
    good_matches = [
        pair[0]
        for pair in raw_matches
        if len(pair) == 2 and pair[0].distance < SIFT_RATIO_THRESH * pair[1].distance
    ]
    if len(good_matches) < MIN_HOMOGRAPHY_INLIERS:
        return None, len(good_matches)

    src_pts = np.float32([kp_cad[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_real[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    H, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, RANSAC_REPROJ_THRESH)
    inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0

    if H is None or inliers < MIN_HOMOGRAPHY_INLIERS:
        return None, inliers
    if not _is_valid_homography(H, mask_img, real_img.shape[:2]):
        return None, 0
    return H.astype(np.float32), inliers


def _align_multiscale_edges_ecc(
    cad_img: np.ndarray, mask_img: np.ndarray, real_img: np.ndarray
) -> Optional[np.ndarray]:
    """Align CAD to Real via coarse multi-scale edge template matching + ECC affine refinement."""
    ys, xs = np.where(mask_img > 0)
    if len(xs) == 0:
        return None
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    ds = 0.25
    cad_edge_full = _edge_magnitude(cad_img)
    real_edge_full = _edge_magnitude(real_img)
    real_edge_ds = cv2.resize(real_edge_full, (0, 0), fx=ds, fy=ds)

    fg_dilated = cv2.dilate((mask_img > 0).astype(np.uint8), np.ones((15, 15), np.uint8))
    cad_edge_crop = (cad_edge_full * fg_dilated)[y1:y2, x1:x2]

    best_score, best_sc, best_rx, best_ry = -1.0, 1.0, float(x1), float(y1)
    h_cad, w_cad = cad_img.shape[:2]
    h_real, w_real = real_img.shape[:2]
    base_scale = min(w_real / max(w_cad, 1), h_real / max(h_cad, 1))
    for sc in base_scale * np.linspace(0.85, 1.30, 31):
        tw = int((x2 - x1) * ds * sc)
        th = int((y2 - y1) * ds * sc)
        if tw >= real_edge_ds.shape[1] or th >= real_edge_ds.shape[0] or tw < 20 or th < 20:
            continue
        tmpl = cv2.resize(cad_edge_crop, (tw, th))
        res = cv2.matchTemplate(real_edge_ds, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            best_score = float(max_val)
            best_sc = float(sc)
            best_rx = max_loc[0] / ds
            best_ry = max_loc[1] / ds

    if best_score < 0:
        return None

    tx = best_rx - best_sc * x1
    ty = best_ry - best_sc * y1
    warp_matrix = np.array([[best_sc, 0.0, tx], [0.0, best_sc, ty]], dtype=np.float32)

    cad_half = cv2.resize(cad_edge_full, (0, 0), fx=0.5, fy=0.5)
    real_half = cv2.resize(real_edge_full, (0, 0), fx=0.5, fy=0.5)
    fg_half = cv2.resize(fg_dilated, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    warp_half = warp_matrix.copy()
    warp_half[:, 2] *= 0.5

    try:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
        _, warp_half = cv2.findTransformECC(
            real_half, cad_half, warp_half, cv2.MOTION_AFFINE, criteria, fg_half
        )
        warp_half[:, 2] *= 2.0
        warp_matrix = warp_half
    except cv2.error:
        pass

    return np.vstack([warp_matrix, [0.0, 0.0, 1.0]]).astype(np.float32)


def compute_cad_to_real_homography(
    cad_img: np.ndarray, mask_img: np.ndarray, real_img: np.ndarray
) -> Tuple[Optional[np.ndarray], str]:
    """Estimate CAD-to-Real alignment matrix H, trying SIFT+RANSAC with Edge+ECC fallback."""
    H_sift, inliers = _try_sift_homography(cad_img, mask_img, real_img)
    if H_sift is not None:
        return H_sift, f"SIFT+RANSAC ({inliers} valid inliers)"

    H_edge = _align_multiscale_edges_ecc(cad_img, mask_img, real_img)
    if H_edge is not None:
        return H_edge, "Multi-scale Edge + ECC refinement"
    return None, "Alignment failed"


def verify_parts(
    cad_img: np.ndarray,
    mask_img: np.ndarray,
    real_img: np.ndarray,
    parts: List[PartInfo],
    H: Optional[np.ndarray],
    match_threshold: float = MATCH_THRESHOLD,
    uncertain_margin: float = UNCERTAIN_MARGIN,
) -> List[PartMatchResult]:
    """Verify presence of each part in `real_img` using alignment matrix `H`."""
    if H is None:
        return [
            PartMatchResult(
                name=p.name,
                stencil_value=p.stencil_value,
                status="UNCERTAIN",
                score=0.0,
                cad_pixels=int(np.count_nonzero(mask_img == p.stencil_value)),
                reason="Alignment failed",
            )
            for p in parts
        ]

    h_real, w_real = real_img.shape[:2]
    warped_cad = cv2.warpPerspective(cad_img, H, (w_real, h_real))
    warped_mask = cv2.warpPerspective(mask_img, H, (w_real, h_real), flags=cv2.INTER_NEAREST)

    edge_cad = _edge_magnitude(warped_cad)
    edge_real = _edge_magnitude(real_img)
    real_gray = cv2.cvtColor(real_img, cv2.COLOR_BGR2GRAY)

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
        warped_pixels = int(np.count_nonzero(part_w_mask))
        if warped_pixels < MIN_PART_PIXELS:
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

        pm_dil = cv2.dilate(part_w_mask, np.ones((9, 9), np.uint8))
        ys, xs = np.where(pm_dil > 0)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

        edge_ratio = float(edge_real[pm_dil > 0].mean()) / max(
            float(edge_cad[pm_dil > 0].mean()), 1.0
        )
        real_std = float(real_gray[part_w_mask > 0].std())

        tmpl = edge_cad[y1:y2, x1:x2] * pm_dil[y1:y2, x1:x2]
        sx1 = max(0, x1 - LOCAL_SEARCH_PAD_PX)
        sy1 = max(0, y1 - LOCAL_SEARCH_PAD_PX)
        sx2 = min(w_real, x2 + LOCAL_SEARCH_PAD_PX)
        sy2 = min(h_real, y2 + LOCAL_SEARCH_PAD_PX)
        search = edge_real[sy1:sy2, sx1:sx2]

        if search.shape[0] >= tmpl.shape[0] and search.shape[1] >= tmpl.shape[1]:
            res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
            _, gncc, _, _ = cv2.minMaxLoc(res)
        else:
            gncc = 0.0

        edge_term = min(1.0, edge_ratio / 0.90)
        gncc_term = min(1.0, max(0.0, float(gncc)) / 0.10)
        if warped_pixels < 50000:
            std_term = min(1.0, real_std / 24.0)
            score = 0.35 * edge_term + 0.35 * gncc_term + 0.30 * std_term
        else:
            score = 0.50 * edge_term + 0.50 * gncc_term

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
