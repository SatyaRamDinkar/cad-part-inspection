# CAD-to-Real Part Presence Inspection

Automated Computer Vision pipeline for industrial quality control that verifies whether parts in a digital CAD assembly are **PRESENT**, **ABSENT**, or **UNCERTAIN** in real-world photographs.

> **Note:** This is a standalone Python CLI pipeline—no local web server or localhost setup is required. All annotated images and CSV reports are generated directly in `./outputs`.

---

## Problem Statement
Given:
- `FG_00.png`: Rendered digital CAD model of the assembly
- `Mask_00_00.bmp`: Per-part segmentation mask where each part has a unique stencil pixel value
- `0000.json`: Mapping from part names to stencil pixel values
- `BG_00*.png`: Real-world photographs of the physical assembly

**Goal (Problem Statement 1):** Determine whether each part listed in `0000.json` is `PRESENT`, `ABSENT`, or `UNCERTAIN` in the real photograph, and output annotated CAD/Real visualizations alongside a structured summary table.

---

## Approach & Alternatives Considered

### Chosen Approach: Global SIFT + RANSAC Homography Alignment with Local Gradient/NCC Verification
1. **Global CAD-to-Real Alignment:**
   - Extracts SIFT keypoints from `FG_00.png` (masked to the foreground assembly) and `BG_00*.png`, matches them using Lowe's ratio test (`0.75`), and estimates a global homography $H$ via RANSAC.
   - **Why:** A single global homography handles viewpoint, scale, and rotation differences across the entire assembly simultaneously, which is far more reliable than matching tiny individual fasteners (M8/M10 nuts and washers) independently.
2. **Per-Part Local Verification:**
   - Warps `FG_00.png` and `Mask_00_00.bmp` into the real image's coordinate frame using $H$.
   - Computes a weighted similarity score (`0.65 * Sobel_gradient_correlation + 0.35 * CLAHE_NCC`) within each part's masked bounding box.
3. **Decision Logic:**
   - `score >= 0.35` -> **`PRESENT`**
   - `score <= 0.25` -> **`ABSENT`**
   - `0.25 < score < 0.35` (or `< 100` CAD pixels / failed homography) -> **`UNCERTAIN`**

### Alternatives Considered
- **Per-part ORB/SIFT matching:** Fails on small or textureless parts (e.g., washers and nuts) that lack enough distinct keypoints.
- **Multi-scale template matching:** Sensitive to perspective distortion, rotation, and lighting differences between synthetic CAD renders and real photographs.
- **Pretrained vision models (CLIP / SAM):** Adds heavy runtime dependencies and GPU requirements without solving geometric CAD-to-Real alignment on its own.

---

## Project Structure
```text
cad-part-inspection/
├── main.py               # Single CLI entry point
├── requirements.txt      # Pinned dependencies
├── README.md             # Documentation & Problem Statement 2 architecture
├── .gitignore            # Excludes data/, outputs/, __pycache__/, .venv/
└── src/
    ├── loader.py         # Dataset discovery, image/mask/JSON loading
    ├── matcher.py        # SIFT+RANSAC homography & per-part scoring
    └── visualizer.py     # Annotated CAD/Real PNGs & CSV/console summaries
```

---

## Setup & Usage

### 1. Environment Setup (Python 3.12+)
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Pipeline
```bash
python main.py --data_dir ./data --output_dir ./outputs
```
Optional flag:
- `--threshold 0.30` (match score threshold; default `0.30` with `±0.05` `UNCERTAIN` margin)

---

## Output Files (`./outputs/`)
For each discovered sample `<prefix>`:
- `<prefix>_CAD_annotated.png`: CAD render with part contours and labels (**Green** = `PRESENT`, **Red** = `ABSENT`, **Yellow** = `UNCERTAIN`).
- `<prefix>_Real_annotated.png`: Real photograph with projected contours and labels for `PRESENT` (and `UNCERTAIN`) parts; `ABSENT` parts are omitted from the real image since they have no location there.
- `<prefix>_summary.csv`: CSV table with columns `part_name, pixel_value, status, match_score`.

### Sample Results
| Sample | Total Parts | PRESENT | ABSENT | UNCERTAIN | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `TestCase1_BG_00` | 32 | 23 | 0 | 9 | 13 RANSAC inliers |
| `TestCase1_BG_00_TestImage` | 32 | 14 | 0 | 18 | 53 RANSAC inliers |
| `TestCase1_BG_00_TestImage2` | 32 | 22 | 0 | 10 | — |
| `TestCase1_BG_00_TestImage3` | 32 | 23 | 0 | 9 | — |
| `TestCase2_BG_00` | 32 | 0 | 0 | 32 | 5 RANSAC inliers (homography failed gracefully) |

---

## Known Limitations & Failure Cases
- **Planar Homography Assumption:** A single 2D homography approximates 3D assemblies best when the camera viewpoint is close to the CAD view. Large 3D perspective shifts (e.g., `TestCase2_BG_00`) can yield too few RANSAC inliers, causing alignment to fail gracefully (`UNCERTAIN`).
- **Occluded or Small Parts:** Parts with `< 100` visible pixels in `Mask_00_00.bmp` or projected out of bounds cannot be verified reliably and are marked `UNCERTAIN`.
- **Specular Reflections:** Strong glare on bare metal fasteners can distort local gradients and lower match scores.

---

## Extending to Problem Statement 2 (Location & Dimension Verification)
To verify whether present parts are at the **correct location** and have the **correct dimensions** relative to the CAD model:
1. **3D Pose & Scale Calibration:** Estimate the 6-DoF camera pose (Perspective-n-Point using 3D CAD keypoints and 2D real detections) and calibrate pixel-to-millimeter scale using a known reference dimension (e.g., `box` or `side_cover`).
2. **Real-Image Instance Segmentation:** Run a segmentation model (e.g., SAM2 prompted by projected CAD bounding boxes/centroids) on the real image to extract each part's actual 2D silhouette.
3. **Geometric Comparison:**
   - **Location Error:** Measure the Euclidean distance (in mm) between the projected CAD centroid and the detected real centroid, plus mask IoU.
   - **Dimension Error:** Compare the oriented bounding box (width, height, aspect ratio) and area of the real part mask against the projected CAD mask, flagging parts exceeding a tolerance threshold (e.g., `> 5%` dimensional deviation or `> 3 mm` positional offset).
