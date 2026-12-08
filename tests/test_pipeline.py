"""Unit tests for the CAD-to-Real inspection pipeline."""

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.geometry_checker import check_part_geometry
from src.loader import PartInfo, discover_test_cases, load_part_map
from src.matcher import compute_cad_to_real_homography, verify_parts


class TestInspectionPipeline(unittest.TestCase):
    """Verify loader, matcher, and geometry checker on synthetic fixtures."""

    def test_load_both_json_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "nested.json"
            p1.write_text(
                json.dumps({"Mask_00_00.bmp": [{"Name": "bolt", "StencilValue": 3}]}),
                encoding="utf-8",
            )
            p2 = Path(tmp) / "flat.json"
            p2.write_text(json.dumps({"washer": 5}), encoding="utf-8")

            res1 = load_part_map(p1)
            res2 = load_part_map(p2)
            self.assertEqual(res1, [PartInfo("bolt", 3)])
            self.assertEqual(res2, [PartInfo("washer", 5)])

    def test_present_and_absent_detection_synthetic(self) -> None:
        h, w = 400, 400
        cad = np.zeros((h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)

        # Draw two distinct textured parts: plate (1) and bolt (2)
        cv2.rectangle(cad, (80, 80), (320, 320), (140, 120, 90), -1)
        cv2.rectangle(cad, (80, 80), (320, 320), (220, 220, 220), 4)
        cv2.rectangle(mask, (80, 80), (320, 320), 1, -1)

        cv2.circle(cad, (200, 200), 35, (200, 200, 200), -1)
        cv2.circle(cad, (200, 200), 35, (30, 30, 30), 3)
        cv2.line(cad, (175, 200), (225, 200), (40, 40, 40), 3)
        cv2.circle(mask, (200, 200), 35, 2, -1)

        # Real image omits part 2 (bolt) and shifts assembly slightly (+6, +4)
        real = np.full((h, w, 3), 60, dtype=np.uint8)
        cv2.rectangle(real, (86, 84), (326, 324), (140, 120, 90), -1)
        cv2.rectangle(real, (86, 84), (326, 324), (220, 220, 220), 4)

        parts = [PartInfo("plate", 1), PartInfo("bolt", 2), PartInfo("occluded", 3)]
        H, _ = compute_cad_to_real_homography(cad, mask, real)
        self.assertIsNotNone(H)

        results = verify_parts(cad, mask, real, parts, H)
        by_name = {r.name: r for r in results}
        self.assertEqual(by_name["plate"].status, "PRESENT")
        self.assertEqual(by_name["bolt"].status, "ABSENT")
        self.assertEqual(by_name["occluded"].status, "UNCERTAIN")

        geo = check_part_geometry(cad, mask, real, H, results)
        self.assertEqual(len(geo), 1)
        self.assertEqual(geo[0].name, "plate")
        self.assertEqual(geo[0].geometry_status, "OK")

    def test_discover_real_data_if_present(self) -> None:
        data_dir = Path("data")
        if data_dir.exists():
            cases = discover_test_cases(data_dir)
            self.assertGreaterEqual(len(cases), 1)


if __name__ == "__main__":
    unittest.main()
