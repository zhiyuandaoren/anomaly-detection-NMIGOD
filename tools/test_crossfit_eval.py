"""Small protocol checks using untrained models."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from crossfit_eval import calibrate, load_detector, outer_split, set_split, train_scores


class CrossfitProtocolTests(unittest.TestCase):
    def test_outer_split_and_fixed_masks_are_disjoint(self):
        y = np.array([0] * 80 + [1] * 20)
        labeled, evaluation = outer_split(y, 42)
        self.assertEqual(len(labeled), 20)
        self.assertEqual(len(evaluation), 80)
        self.assertEqual(len(np.intersect1d(labeled, evaluation)), 0)
        self.assertEqual(int(y[labeled].sum()), 4)
        dummy = type("Detector", (), {"y_true": y})()
        set_split(dummy, labeled[:10], labeled[10:], evaluation)
        self.assertEqual(int(dummy.train_mask.sum()), 10)
        self.assertEqual(int(dummy.val_mask.sum()), 10)
        self.assertFalse(np.any(dummy.labeled_mask & dummy.eval_mask))

    def test_gcn_lof_scores_scalar_logits(self):
        path = Path(__file__).resolve().parents[1] / "datasets/iris.csv"
        data = pd.read_csv(path)
        labels = data["class"].eq("anomaly").to_numpy(dtype=int)
        labeled, evaluation = outer_split(labels, 42)
        scores, actual_labels = train_scores(
            load_detector("GCN-LOF"), "GCN-LOF", data, 42, 0,
            labeled, np.array([], dtype=int), evaluation,
        )
        np.testing.assert_array_equal(actual_labels, labels)
        self.assertEqual(scores.shape, labels.shape)
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())

    def test_rare_anomaly_fallback_is_predeclared(self):
        y = np.array([1, 0, 0, 0, 0] + [1, 0] * 10)
        labeled = np.arange(5)
        for method in ("GCN", "GCN-LOF", "NMIGOD"):
            fraction, audit = calibrate(method, [], labeled, y)
            self.assertEqual(fraction, 0.2)
            self.assertEqual(audit["mode"], "rare_fallback")

    def test_oof_calibration_does_not_read_evaluation_labels(self):
        labeled = np.arange(40)
        y = np.array([0] * 20 + [1] * 20 + [0] * 20)
        gcn = np.linspace(0, 1, len(y))
        folds = [(labeled[:20], gcn), (labeled[20:], gcn)]
        original = calibrate("NMIGOD", folds, labeled, y)
        changed = y.copy()
        changed[40:] = 1
        self.assertEqual(original, calibrate("NMIGOD", folds, labeled, changed))
        with self.assertRaises(AssertionError):
            calibrate("NMIGOD", folds[:1], labeled, y)


if __name__ == "__main__":
    unittest.main()
