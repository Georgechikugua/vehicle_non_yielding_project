from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "PyTorch is required for temporal comparisons")
class TemporalComparisonTests(unittest.TestCase):
    def test_heads_accept_sequences_and_temporal_heads_can_use_order(self):
        import torch

        from crosswalk_data.temporal import DEFAULTS, FRAME_COUNT, FEATURE_SIZE, MODEL_NAMES, build_model

        torch.manual_seed(42)
        inputs = torch.randn(1, FRAME_COUNT, FEATURE_SIZE)
        with torch.inference_mode():
            for name in MODEL_NAMES:
                with self.subTest(model=name):
                    model = build_model(name, DEFAULTS).eval()
                    scores = model(inputs)
                    reversed_scores = model(inputs.flip(dims=[1]))
                    self.assertEqual(tuple(scores.shape), (1, 2))
                    self.assertTrue(torch.isfinite(scores).all())
                    if name == "mean_pool":
                        torch.testing.assert_close(scores, reversed_scores)
                    else:
                        self.assertFalse(torch.allclose(scores, reversed_scores))

    def test_threshold_diagnostics_do_not_split_score_ties(self):
        from crosswalk_data.temporal import threshold_diagnostics

        diagnostics = threshold_diagnostics([0, 1, 1, 1], [0.9, 0.9, 0.2, 0.1], recall_target=1.0)
        self.assertEqual(diagnostics["at_minimum_recall"]["fp"], 1)
        self.assertIsNone(diagnostics["best_f1_above_always_non_violation_accuracy"])
        self.assertFalse(diagnostics["any_threshold_beats_both_constants"])

    def test_threshold_diagnostics_minimize_false_alarms_at_target_recall(self):
        from crosswalk_data.temporal import threshold_diagnostics

        diagnostics = threshold_diagnostics([0, 1, 0, 1, 1], [0.8, 0.8, 0.7, 0.6, 0.6], recall_target=0.5)
        self.assertAlmostEqual(diagnostics["at_minimum_recall"]["threshold"], 0.7)
        self.assertEqual(diagnostics["at_minimum_recall"]["tp"], 2)
        self.assertEqual(diagnostics["at_minimum_recall"]["fp"], 1)
        self.assertTrue(diagnostics["any_threshold_beats_both_constants"])


if __name__ == "__main__":
    unittest.main()
