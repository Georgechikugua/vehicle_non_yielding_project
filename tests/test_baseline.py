import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from crosswalk_data.baseline import load_cached_features, standardize_from_training
from crosswalk_data.features import crop_frame, sampled_frames
from crosswalk_data.metrics import classification_metrics
from crosswalk_data.splits import partition_rows


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for number in (1, 2, 3, 5, 7):
            for label in (0, 1):
                self.rows.append({"clip_id": f"video{number}_class{label}", "video_id": f"video_{number:03d}",
                                  "cv1_split": "train" if number % 2 else "test", "label": str(label),
                                  "label_name": "violation" if label == 0 else "non_violation"})
        self.config = {"benchmark": "cross-video", "full_validation_videos": ["video_005", "video_007"],
                       "train_videos": ["video_001", "video_003"], "validation_videos": ["video_005"]}

    def test_test_set_is_preserved_and_video_groups_are_disjoint(self):
        parts = partition_rows(self.rows, self.config)
        self.assertEqual({r["video_id"] for r in parts["test"]}, {"video_002"})
        train = {r["video_id"] for r in parts["train"]}
        validation = {r["video_id"] for r in parts["validation"]}
        self.assertFalse(train & validation)
        self.assertTrue(all(r["cv1_split"] == "train" for r in parts["pilot_validation"]))

    def test_official_test_video_cannot_be_used_for_validation(self):
        config = copy.deepcopy(self.config); config["full_validation_videos"].append("video_002")
        with self.assertRaises(ValueError):
            partition_rows(self.rows, config)

    def test_pilot_cannot_cross_full_validation_assignment(self):
        config = copy.deepcopy(self.config); config["train_videos"].append("video_007")
        with self.assertRaises(ValueError):
            partition_rows(self.rows, config)


class FeatureTests(unittest.TestCase):
    def test_sampling_includes_both_endpoints(self):
        self.assertEqual(sampled_frames(10, 40, 4), [10, 20, 30, 40])

    def test_crops_use_source_pixels_and_convert_bgr_to_rgb(self):
        frame = np.zeros((1100, 1200, 3), dtype=np.uint8)
        frame[50:470, 20:580] = [10, 20, 30]
        crop = crop_frame(frame, scene=0, direction=1)
        self.assertEqual(crop.shape, (224, 224, 3))
        np.testing.assert_array_equal(crop[0, 0], [30, 20, 10])

    def test_standardization_fits_training_only(self):
        normalized, mean, std = standardize_from_training(np.array([[0.0], [2.0], [1000.0]]), 2)
        np.testing.assert_allclose(mean, [1.0]); np.testing.assert_allclose(std, [1.0])
        self.assertEqual(normalized[2, 0], 999.0)

    def test_cache_rejects_manifest_label_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.npz"
            np.savez(path, features=np.zeros((2, 2, 512)), clip_ids=np.array(["a", "b"]),
                     labels=np.array([0, 1]), metadata=json.dumps({}))
            rows = [{"clip_id": "a", "label": "1"}, {"clip_id": "b", "label": "1"}]
            with self.assertRaises(ValueError):
                load_cached_features(path, rows)

    def test_constant_training_channel_uses_unit_scale(self):
        normalized, mean, std = standardize_from_training(np.array([[0.0], [0.0], [10.0]]), 2)
        np.testing.assert_allclose(std, [1.0])
        self.assertEqual(normalized[2, 0], 10.0)


class MetricTests(unittest.TestCase):
    def test_official_class_zero_is_the_metric_positive(self):
        result = classification_metrics([0, 1, 0, 1], [0.9, 0.1, 0.8, 0.2])
        self.assertEqual(result["violation_f1"], 1.0)
        self.assertEqual(result["average_precision"], 1.0)
        self.assertEqual(result["confusion_matrix"], [[2, 0], [0, 2]])

    def test_majority_prediction_has_zero_violation_recall(self):
        result = classification_metrics([0, 1, 1, 1], [0, 0, 0, 0])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["violation_recall"], 0.0)
        self.assertEqual(result["average_precision"], 0.25)

    def test_invalid_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            classification_metrics([0, 1], [float("nan"), 0.5])


if __name__ == "__main__":
    unittest.main()
