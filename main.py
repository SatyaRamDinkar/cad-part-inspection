"""CLI entry point for CAD-to-Real part presence inspection."""

import argparse
from pathlib import Path
import sys

from src.geometry_checker import check_part_geometry, save_geometry_summary
from src.loader import discover_test_cases, load_images, load_part_map
from src.matcher import (
    MATCH_THRESHOLD,
    UNCERTAIN_MARGIN,
    compute_cad_to_real_homography,
    verify_parts,
)
from src.visualizer import save_and_print_summary, save_visual_outputs


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Inspect CAD vs Real assembly images for part presence."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("./data"),
        help="Path to the dataset directory (default: ./data).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("./outputs"),
        help="Directory to save annotated images and CSV summaries (default: ./outputs).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=MATCH_THRESHOLD,
        help=f"Match score threshold (default: {MATCH_THRESHOLD}).",
    )
    parser.add_argument(
        "--check_geometry",
        action="store_true",
        help="Run Problem Statement 2 location & dimension verification on PRESENT parts.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the full part-presence pipeline on all discovered test cases."""
    args = parse_args()
    cases = discover_test_cases(args.data_dir)
    print(f"Discovered {len(cases)} test case(s) in {args.data_dir}")

    failures = []
    for case in cases:
        parts = load_part_map(case.json_path)
        for real_path in case.real_paths:
            prefix = f"{case.case_name}_{real_path.stem}"
            print(f"\nProcessing {prefix} ({len(parts)} parts)...")
            try:
                cad_img, mask_img, real_img = load_images(
                    case.cad_path, case.mask_path, real_path
                )
                H, inliers = compute_cad_to_real_homography(cad_img, mask_img, real_img)
                if H is None:
                    print(f"  [WARNING] Homography failed for {prefix} (inliers={inliers}).")
                else:
                    print(f"  Homography estimated with {inliers} RANSAC inliers.")

                results = verify_parts(
                    cad_img,
                    mask_img,
                    real_img,
                    parts,
                    H,
                    match_threshold=args.threshold,
                    uncertain_margin=UNCERTAIN_MARGIN,
                )
                save_visual_outputs(
                    args.output_dir, prefix, cad_img, mask_img, real_img, H, results
                )
                save_and_print_summary(args.output_dir, prefix, results)
                if args.check_geometry:
                    geo_results = check_part_geometry(mask_img, real_img, H, results)
                    save_geometry_summary(args.output_dir, prefix, geo_results)
                    ok_cnt = sum(1 for g in geo_results if g.geometry_status == "OK")
                    print(f"  Geometry check (PS2): {ok_cnt}/{len(geo_results)} PRESENT parts OK.")
            except Exception as exc:
                print(f"  [ERROR] Failed processing {prefix}: {exc}")
                failures.append((prefix, str(exc)))

    print(f"\nAll outputs saved to {args.output_dir.resolve()}")
    if failures:
        print("\nFailures:")
        for prefix, err in failures:
            print(f"  - {prefix}: {err}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
