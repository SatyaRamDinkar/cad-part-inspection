# CAD-to-Real Part Presence Inspection

## Problem Summary
Given a digital CAD assembly render (`FG_00.png`), its per-part segmentation mask (`Mask_00_00.bmp`), a part-to-pixel-value mapping (`0000.json`), and one or more real-world photographs (`BG_00*.png`), determine whether each part listed in the JSON is **PRESENT**, **ABSENT**, or **UNCERTAIN** in the real photograph, and produce annotated visual outputs and tabular summaries.

## Approach & Alternatives Considered
1. **Chosen Approach — Global SIFT + RANSAC Homography Alignment with Local Gradient/NCC Verification:**
   - **Alignment:** Extracts SIFT keypoints from the CAD render (masked to the foreground assembly) and the real photograph, matches them with Lowe's ratio test (`0.75`), and estimates a global homography $H$ via RANSAC.
   - **Verification:** Warps the CAD render and segmentation mask into the real image's coordinate frame using $H$, then computes a weighted similarity score (`0.65 * Sobel_gradient_correlation + 0.35 * CLAHE_NCC`) within each part's masked bounding box.
   - **Why:** A single global homography handles viewpoint, scale, and rotation differences across the entire assembly simultaneously, which is much more reliable than matching tiny individual fasteners (M8/M10 nuts and washers) independently. It is fast, deterministic, and requires no GPU or external model weights.
2. **Alternatives Considered:**
   - **Per-part ORB/SIFT matching:** Fails on small or textureless parts (e.g., washers and nuts) that lack enough distinct keypoints.
   - **Multi-scale template matching:** Sensitive to perspective distortion, rotation, and lighting differences between synthetic CAD renders and real photographs.
   - **Pretrained vision models (CLIP / SAM):** Adds heavy runtime dependencies and GPU requirements without solving geometric CAD-to-Real alignment on its own.

## Setup Instructions
- **Python:** Python 3.12+
- **Create and activate a virtual environment:**
  ```bash
  python -m venv .venv
  # Windows:
  .venv\Scripts\activate
  # Linux/macOS:
  source .venv/bin/activate
  ```
- **Install dependencies:**
  ```bash
  pip install -r requirements.txt
  ```

## How to Run
```bash
python main.py --data_dir ./data --output_dir ./outputs
```
Optional flag:
- `--threshold 0.30` (match score threshold; default `0.30` with `±0.05` `UNCERTAIN` margin).

## Output Files (`./outputs/`)
For each discovered sample `<prefix>`:
- `<prefix>_CAD_annotated.png`: CAD render with part contours and labels (**Green** = `PRESENT`, **Red** = `ABSENT`, **Yellow** = `UNCERTAIN`).
- `<prefix>_Real_annotated.png`: Real photograph with projected contours and labels for `PRESENT` (and `UNCERTAIN`) parts; `ABSENT` parts are omitted from the real image since they have no location there.
- `<prefix>_summary.csv`: CSV table with columns `part_name, pixel_value, status, match_score`.

## Known Limitations & Failure Cases
- **Planar Homography Assumption:** A single 2D homography approximates 3D assemblies best when the camera viewpoint is close to the CAD view. Large 3D perspective shifts (e.g., `TestCase2_BG_00` with only 5 SIFT inliers) cause alignment to fail, marking parts as `UNCERTAIN`.
- **Occluded or Small Parts:** Parts with `< 100` visible pixels in `Mask_00_00.bmp` or projected out of bounds cannot be verified reliably and are marked `UNCERTAIN`.
- **Specular Reflections:** Strong glare on bare metal fasteners can distort local gradients and lower match scores.

## Extending to Problem Statement 2 (Location & Dimension Verification)
To verify whether present parts are at the **correct location** and have the **correct dimensions** relative to the CAD model:
1. **3D Pose & Scale Calibration:** Estimate the 6-DoF camera pose (Perspective-n-Point using 3D CAD keypoints and 2D real detections) and calibrate pixel-to-millimeter scale using a known reference dimension (e.g., `box` or `side_cover`).
2. **Real-Image Instance Segmentation:** Run a segmentation model (e.g., SAM2 prompted by projected CAD bounding boxes/centroids) on the real image to extract each part's actual 2D silhouette.
3. **Geometric Comparison:**
   - **Location Error:** Measure the Euclidean distance (in mm) between the projected CAD centroid and the detected real centroid, plus mask IoU.
   - **Dimension Error:** Compare the oriented bounding box (width, height, aspect ratio) and area of the real part mask against the projected CAD mask, flagging parts exceeding a tolerance threshold (e.g., `> 5%` dimensional deviation or `> 3 mm` positional offset).
