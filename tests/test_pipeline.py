import unittest

import numpy as np

from fracture.imaging import Letterbox, preprocess
from fracture.metrics import detection_metrics
from fracture.prepare import group_split, validate_annotations


class TestPreprocessing(unittest.TestCase):
    def test_round_trip_aligns_with_actual_resize_and_padding(self):
        image = np.full((81, 200), 160, dtype=np.uint8)
        original = [[20, 10, 100, 54], [0, 0, 200, 81]]
        for mode in ("gray", "clahe"):
            result, mapping = preprocess(image, 128, mode)
            self.assertEqual(result.shape, (128, 128))
            self.assertEqual(mapping.content, [0, 38, 128, 90])
            self.assertTrue(np.all(result[:38] == 0))
            self.assertTrue(np.all(result[38:90] > 0))
            np.testing.assert_allclose(mapping.forward(original)[0],
                                       [12.8, 38 + 10 * 52 / 81, 64, 38 + 54 * 52 / 81])
            np.testing.assert_allclose(mapping.forward(original)[1], mapping.content)
            np.testing.assert_allclose(mapping.inverse(mapping.forward(original)), original, atol=1e-5)

    def test_portrait_mapping_clips_and_handles_negative_targets(self):
        mapping = Letterbox.fit(80, 200, 128)
        self.assertEqual(mapping.content, [38, 0, 89, 128])
        np.testing.assert_allclose(mapping.inverse([[0, -3, 128, 130]]), [[0, 0, 80, 200]])
        self.assertEqual(mapping.forward([]).shape, (0, 4))


class TestAudit(unittest.TestCase):
    def test_box_bounds_and_negative_verification(self):
        self.assertEqual(validate_annotations(20, 20, 0, 0, None, []), ([], []))
        invalid = [{"bbox": [10, 5, 15, 2]}]
        self.assertEqual(validate_annotations(20, 20, 1, 1, None, invalid), ([], ["invalid_box"]))
        valid = [{"bbox": [10, 5, 6, 2]}]
        self.assertEqual(validate_annotations(20, 20, 0, 0, None, valid),
                         ([[10, 5, 16, 7]], ["metadata_box_count_mismatch",
                                              "metadata_coco_label_conflict"]))

    def test_patient_and_duplicates_are_grouped_transitively(self):
        rows = [dict(image_id=str(index), pixel_sha256=pixel, patient=patient, fractured=label)
                for index, (pixel, patient, label) in enumerate(
                    [("a", "patient-1", 1), ("b", "patient-1", 0), ("b", "", 0)]
                    + [(str(k), "", k % 2) for k in range(10)])]
        copy = [row.copy() for row in rows]
        group_split(rows, 71)
        group_split(copy, 71)
        self.assertEqual(rows, copy)
        self.assertEqual(len({row["group"] for row in rows[:3]}), 1)
        self.assertEqual(len({row["split"] for row in rows[:3]}), 1)
        self.assertEqual({row["split"] for row in rows}, {"train", "val", "test"})


class TestAP(unittest.TestCase):
    def test_higher_ranked_false_positive_affects_ap_and_duplicate_matches_once(self):
        box = [0, 0, 12, 12]
        gt = {"positive": [box], "negative": []}
        predictions = {
            "positive": {"boxes": [box, box], "scores": [0.8, 0.6]},
            "negative": {"boxes": [box], "scores": [0.9]},
        }
        measured, _ = detection_metrics(gt, predictions, threshold=0.6)
        self.assertAlmostEqual(measured["ap50"], 0.5)
        self.assertEqual([measured[key] for key in ("tp", "fp", "fn")], [1, 2, 0])
        selected, _ = detection_metrics(gt, predictions)
        self.assertEqual(selected["threshold"], 0.8)

    def test_missing_detections_keep_positive_images_in_denominator(self):
        measured, _ = detection_metrics({"positive": [[0, 0, 12, 12]]}, {})
        self.assertEqual(measured["ap50"], 0)
        self.assertEqual(measured["fn"], 1)


if __name__ == "__main__":
    unittest.main()
