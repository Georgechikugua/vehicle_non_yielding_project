import copy
import unittest

import numpy as np

from crosswalk_data.validation import apply_saved_head, select_added_rows


class ExpansionIsolationTests(unittest.TestCase):
    def setUp(self):
        self.training = [{"clip_id": "train", "video_id": "video_001"}]
        self.original = [{"clip_id": "old", "video_id": "video_003"}]
        self.added = [{"clip_id": "new0", "video_id": "video_005", "cv1_split": "train", "experiment_split": "validation", "label": "0"},
                      {"clip_id": "new1", "video_id": "video_005", "cv1_split": "train", "experiment_split": "validation", "label": "1"}]
        self.config = {"mode": "inference_only", "threshold": 0.5, "validation_videos": ["video_005"],
                       "original_validation_videos": ["video_003"], "expected_added_events": 2,
                       "expected_added_violations": 1, "expected_original_events": 1}

    def test_only_preassigned_unseen_validation_is_selected(self):
        result = select_added_rows(self.added, self.original, self.training, self.config)
        self.assertEqual([r["clip_id"] for r in result], ["new0", "new1"])
        self.assertIsNot(result[0], self.added[0])

    def test_training_video_cannot_be_added(self):
        config = copy.deepcopy(self.config); config["validation_videos"] = ["video_001"]
        with self.assertRaises(ValueError):
            select_added_rows(self.added, self.original, self.training, config)

    def test_official_test_input_is_rejected(self):
        rows = copy.deepcopy(self.added); rows[0]["cv1_split"] = "test"
        with self.assertRaises(ValueError):
            select_added_rows(rows, self.original, self.training, self.config)

    def test_modified_cohort_counts_are_rejected(self):
        with self.assertRaises(ValueError):
            select_added_rows(self.added[:1], self.original, self.training, self.config)


class FixedHeadTests(unittest.TestCase):
    def test_extreme_added_example_does_not_refit_statistics_or_change_prior_scores(self):
        import torch
        checkpoint = {"feature_mean": torch.tensor([1., 1.]), "feature_std": torch.tensor([2., 1.]),
                      "head": {"weight": torch.tensor([[0., 1.], [0., 0.]]), "bias": torch.zeros(2)}}
        before = {"mean": checkpoint["feature_mean"].clone(), "weight": checkpoint["head"]["weight"].clone()}
        features = np.array([[[0., 2.], [2., 4.]]], dtype=np.float32)
        first = apply_saved_head(features, checkpoint, device="cpu")
        expanded = apply_saved_head(np.concatenate([features, np.full_like(features, 1e6)]), checkpoint, device="cpu")
        self.assertAlmostEqual(float(first[0]), 1/(1+np.exp(-2)), places=6)
        np.testing.assert_array_equal(first, expanded[:1])
        self.assertTrue(torch.equal(checkpoint["feature_mean"], before["mean"]))
        self.assertTrue(torch.equal(checkpoint["head"]["weight"], before["weight"]))


if __name__ == "__main__":
    unittest.main()
