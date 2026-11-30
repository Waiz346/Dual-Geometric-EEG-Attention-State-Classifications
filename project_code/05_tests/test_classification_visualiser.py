"""Visualisation checks; the saved-run test reads real predictions without retraining."""
import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import classification_visualiser as vis
import loso_training_pipeline as exp

class VisualizationTests(unittest.TestCase):
    def test_pipeline_exposes_all_core_training_and_prediction_entrypoints(self):
        required = {
            "DualGeometricClassifier", "PoincareBall", "Trainer",
            "fit_features", "session_calibration", "smooth_predictions",
            "select_epoch", "score", "run_protocol", "aggregate_protocol",
        }
        self.assertTrue(required.issubset(set(dir(exp))))
        self.assertTrue(callable(vis.export_protocol))

    def test_successful_run_automatically_exports_process_view(self):
        with patch.object(exp, "run_protocol", return_value=Path("test-output")) as run, \
             patch.object(exp, "aggregate_protocol", return_value={"completed_final_fits": 120, "expected_final_fits": 120}), \
             patch.object(exp, "aggregate_sensitivities"), patch.object(vis, "export_protocol") as export, contextlib.redirect_stdout(io.StringIO()):
            exp.main(["--run", "--device", "cpu"])
        run.assert_called_once(); export.assert_called_once_with(Path("test-output"), max_frames=0)

    def test_smoke_export_is_sampled_and_no_visualization_can_skip(self):
        for skip in [False, True]:
            with patch.object(exp, "run_protocol", return_value=Path("test-output")), \
                 patch.object(exp, "aggregate_protocol", return_value={"completed_final_fits": 8, "expected_final_fits": 40}), \
                 patch.object(exp, "aggregate_sensitivities"), patch.object(vis, "export_protocol") as export, contextlib.redirect_stdout(io.StringIO()):
                exp.main(["--smoke", "--device", "cpu"] + (["--no-visualization"] if skip else []))
            if skip: export.assert_not_called()
            else: export.assert_called_once_with(Path("test-output"), max_frames=24)

    def test_saved_real_predictions_and_feature_order_are_preserved(self):
        run = exp.ROOT / "training_results/primary/zero_calibration/fused_poincare/seed_2026/subject_1"
        d = vis.prepare_payload(run)
        with np.load(run / "predictions.npz") as data:
            ix = np.flatnonzero(data["record_id"] == d["record"])
            np.testing.assert_allclose(d["probability"], data["probabilities"][ix])
            np.testing.assert_array_equal(d["raw"], data["raw"][ix])
            np.testing.assert_allclose(d["amplitude"], data["standardized_log_variance"][ix].reshape(-1, 4, 7).mean(axis=2))
        segment = np.asarray(d["segment"]); resets = np.r_[True, np.diff(segment) != 0]
        np.testing.assert_array_equal(np.asarray(d["change"])[resets], 0)
        np.testing.assert_array_equal(np.asarray(d["confidence_change"])[resets], 0)
        self.assertEqual(d["record"], 3)
        self.assertEqual(len(d["y"]), 1208)
        self.assertIn("not preserved", d["projection"])

if __name__ == "__main__":
    unittest.main()
