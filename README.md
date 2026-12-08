# CAD-to-Real Part Presence Inspection

Automated Computer Vision pipeline for industrial quality control that verifies whether parts in a digital CAD assembly are **PRESENT**, **ABSENT**, or **UNCERTAIN** in real-world photographs, with optional location and dimension verification (Problem Statement 2).

> **Note:** This is a standalone Python CLI pipeline—no local web server or localhost setup is required. All annotated images and CSV reports are generated directly in `./outputs`.

---

## Problem Statement
Given:
- `FG_00.png`: Rendered digital CAD model of the assembly
- `Mask_00_00.bmp`: Per-part segmentation mask where each part has a unique stencil pixel value
- `0000.json`: Mapping from part names to stencil pixel values
- `BG_00*.png`: Real-world photographs of the physical assembly

1. **Problem Statement 1:** Determine whether each part listed in `0000.json` is `PRESENT`, `ABSENT`, or `UNCERTAIN` in the real photograph, and output annotated CAD/Real visualizations alongside a structured summary table.
2. **Problem Statement 2:** Verify whether `PRESENT` parts are at the expected location and match CAD dimensions.

---

## Approach & Alternatives Considered

### Chosen Approach: Geometric-Validated SIFT / Multi-Scale Edge + ECC Alignment & Local Gradient Verification
1. **CAD-to-Real Alignment:**
   - First attempts SIFT + RANSAC homography and verifies that the projected assembly bounding box preserves valid scale and orientation (`_is_valid_homography`), preventing degenerate collapses caused by patterned backgrounds.
   - Falls back to **Coarse Multi-Scale Edge Template Matching + ECC Affine Refinement** (`MOTION_AFFINE` on smoothed Sobel gradient magnitudes masked to the CAD foreground), aligning both `TestCase1` and `TestCase2` cleanly.
2. **Per-Part Local Verification:**
   - Warps `FG_00.png` and `Mask_00_00.bmp` into the real image's coordinate frame.
   - Computes a composite presence score combining:
     - **Sobel gradient energy ratio** (`edge_real / edge_cad` inside the dilated part mask)
     - **Tight local gradient NCC** (`cv2.matchTemplate` within `±4 px` to tolerate minor 3D parallax without matching adjacent hole rims)
     - **Interior intensity contrast** (`std` for compact fasteners `< 50,000 px`, separating installed metallic bolts from flat painted-over regions or empty bolt holes)
3. **Decision Logic (`MATCH_THRESHOLD = 0.54`, `UNCERTAIN_MARGIN = 0.06`):**
   - `score >= 0.60` -> **`PRESENT`**
   - `score <= 0.48` -> **`ABSENT`**
   - `0.48 < score < 0.60` (or `< 150` CAD pixels) -> **`UNCERTAIN`**

### Alternatives Considered
- **Unvalidated SIFT-only homography:** Collapses when smooth CAD surfaces meet high-texture real backgrounds (e.g., patterned fabric).
- **Multi-scale intensity template matching:** Fails under color/lighting shifts between synthetic CAD renders and real metal photographs.
- **Pretrained vision models (CLIP / SAM):** Adds heavy runtime dependencies and GPU requirements without solving CAD-to-Real geometric alignment.

---

## Project Structure
```text
cad-part-inspection/
├── main.py                  # Single CLI entry point
├── requirements.txt         # Pinned dependencies
├── README.md                # Documentation & PS2 architecture
├── .gitignore               # Excludes data/, outputs/, __pycache__/, .venv/
└── src/
    ├── __init__.py
    ├── loader.py            # Dataset discovery, image/mask/JSON loading
    ├── matcher.py           # SIFT / Multi-scale Edge+ECC alignment & scoring
    ├── visualizer.py        # Annotated CAD/Real PNGs & CSV/console summaries
    └── geometry_checker.py  # Problem Statement 2 location & dimension verification
└── tests/
    └── test_pipeline.py     # Unit & synthetic pipeline tests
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
Optional flags:
- `--threshold 0.54` (match score threshold; default `0.54` with `±0.06` `UNCERTAIN` margin)
- `--check_geometry` (runs Problem Statement 2 location & dimension verification on `PRESENT` parts and outputs `*_geometry.csv`)

### 3. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## Output Files (`./outputs/`)
For each discovered sample `<prefix>`:
- `<prefix>_CAD_annotated.png`: CAD render with part contours and labels (**Green** = `PRESENT`, **Red** = `ABSENT`, **Yellow** = `UNCERTAIN`).
- `<prefix>_Real_annotated.png`: Real photograph showing projected `PRESENT` contours and labels (`ABSENT` and occluded `0.00` parts are omitted for clarity).
- `<prefix>_summary.csv`: CSV table with columns `part_name, pixel_value, status, match_score`.
- `<prefix>_geometry.csv` *(with `--check_geometry`)*: Location offset (px) and width/height deviations (%) for `PRESENT` parts.

### Verified Results Summary
| Sample | Total | PRESENT | ABSENT | UNCERTAIN | Key Findings |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `TestCase1_BG_00` | 32 | 18 | 0 | 14 | All visible front bolts/washers `PRESENT` |
| `TestCase1_BG_00_TestImage` | 32 | 12 | 4 | 16 | Correctly detects missing `large_washer_1` (`0.036`) & `hex nut ...1.021` (`0.105`) as `ABSENT` |
| `TestCase1_BG_00_TestImage2` | 32 | 19 | 0 | 13 | All visible front assembly parts verified |
| `TestCase1_BG_00_TestImage3` | 32 | 17 | 0 | 15 | Flags corrupted `hex nut ...1.017` (`0.581`) as `UNCERTAIN` |
| `TestCase2_BG_00` | 32 | 11 | 2 | 19 | Correctly detects missing `Bolts_M8_2` (`0.373`) & `Bolts_M8_1` (`0.467`) as `ABSENT` |

---

## Known Limitations & Failure Cases
- **2D Affine / Homography Assumption:** A single global 2D transform aligns the primary front plane accurately, while depth parallax at oblique side faces can leave small offsets on side fasteners.
- **Occluded or Tiny Parts:** Parts with `< 150` visible pixels in `Mask_00_00.bmp` cannot be verified reliably and are marked `UNCERTAIN`.
- **Specular Reflections:** Glare on bare metal surfaces can alter local contrast and edge energy.

---

## Extending Problem Statement 2 to Full 3D Metrology
The included `src/geometry_checker.py` prototype verifies 2D centroid offset (`cv2.matchTemplate`) and bounding-box width/height deviation (`%`). To extend this to full 3D metrology:
1. **6-DoF Pose & Scale Calibration:** Estimate camera extrinsics via Perspective-n-Point (PnP) from 3D CAD coordinates and calibrate pixel-to-millimeter scale using a known reference component (e.g., `box` or `Side cover-1`).
2. **Instance Segmentation:** Prompt a segmentation model (e.g., SAM2) with projected CAD boxes to extract clean real-world part masks independent of lighting or shadows.
3. **3D Tolerance Enforcement:** Convert 2D pixel offsets and oriented bounding box dimensions into millimeters and flag any part exceeding manufacturing tolerances.
