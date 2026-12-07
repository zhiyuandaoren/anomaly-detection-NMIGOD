"""Regression tests for the NMIGOD implementation used by the paper."""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("nmigod_detector", ROOT / "NE_GCN/detector.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
Framework = MODULE.AnomalyDetectionFramework


class NMIGODMethodTests(unittest.TestCase):
    def test_missing_categories_use_the_imputed_group(self):
        fw = Framework()
        fw.df_raw = pd.DataFrame({
            "value": [0.0, 0.2, 0.8, 1.0],
            "kind": ["A", None, None, "B"],
            "class": ["normal"] * 4,
        })
        fw.target_column = "class"
        fw.anomaly_values = ["anomaly"]
        with contextlib.redirect_stdout(io.StringIO()):
            fw.preprocess_data()
            fw._compute_attribute_statistics()
        self.assertEqual(fw.df_processed["kind"].tolist(),
                         ["A", "Unknown", "Unknown", "B"])
        self.assertEqual(fw._cat_codes[1, 0], fw._cat_codes[2, 0])
        self.assertEqual(fw._cat_sizes[0][fw._cat_codes[1, 0]], 2)

    def test_integer_encoded_categories_can_be_declared(self):
        fw = Framework(categorical_columns=["kind"])
        fw.df_raw = pd.DataFrame({
            "value": [0.0, 0.2, 0.8, 1.0],
            "kind": [0, 1, 1, 0],
            "class": ["normal"] * 4,
        })
        fw.target_column = "class"
        fw.anomaly_values = ["anomaly"]
        with contextlib.redirect_stdout(io.StringIO()):
            fw.preprocess_data()
            fw._compute_attribute_statistics()
        self.assertEqual(fw.num_cols, ["value"])
        self.assertEqual(fw.cat_cols, ["kind"])
        self.assertEqual(fw._cat_codes[1, 0], fw._cat_codes[2, 0])

    def test_duplicate_feature_rows_do_not_become_their_own_neighbor(self):
        fw = Framework(k_neighbors=2, use_heom_distance=False)
        features = np.array([[0.0], [0.0], [0.0], [1.0]])
        with contextlib.redirect_stdout(io.StringIO()):
            sources, neighbors = fw._find_knn_pairs(features)
        self.assertEqual(len(neighbors), 8)
        self.assertTrue(np.all(sources != neighbors))

    def test_paper_pipeline_runs_with_separate_evaluation_labels(self):
        fw = Framework(epochs=2, random_state=42)
        fw.df_raw = pd.read_csv(ROOT / "datasets/iris.csv")
        fw.target_column = "class"
        fw.anomaly_values = ["anomaly"]
        with tempfile.TemporaryDirectory() as folder:
            fw.output_folder = folder
            with contextlib.redirect_stdout(io.StringIO()):
                fw.preprocess_data()
                fw.train_model()
                fw.get_anomaly_scores()
                fw.optimize_threshold()
                fw.calculate_metrics_and_topk()
            topk = pd.read_csv(Path(folder) / "topk_metrics.csv")
        self.assertFalse(np.any(fw.labeled_mask & fw.eval_mask))
        self.assertEqual(int(fw.labeled_mask.sum() + fw.eval_mask.sum()), len(fw.scores))
        self.assertFalse(hasattr(fw, "s_nmi_raw"))
        self.assertTrue(np.isfinite(fw.scores).all())
        with torch.no_grad():
            logits, _ = fw.model(fw.X_gcn_tensor, fw.norm_adj)
            expected = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        np.testing.assert_allclose(fw.scores, expected, rtol=0, atol=1e-7)
        self.assertEqual(int(topk["Top_K"].max()), int(fw.eval_mask.sum()))

    def test_export_contains_only_gcn_score(self):
        fw = Framework(epochs=1, random_state=42)
        fw.df_raw = pd.read_csv(ROOT / "datasets/iris.csv")
        fw.target_column = "class"
        fw.anomaly_values = ["anomaly"]
        with tempfile.TemporaryDirectory() as folder:
            fw.output_folder = folder
            with contextlib.redirect_stdout(io.StringIO()):
                fw.preprocess_data()
                fw.train_model()
                fw.get_anomaly_scores()
                fw.optimize_threshold()
                fw.save_results((fw.scores >= fw.best_threshold).astype(int))
            exported = pd.read_csv(Path(folder) / "detection_results.csv")
        self.assertNotIn("NMI_Score", exported)
        self.assertNotIn("Fusion_Beta", exported)
        np.testing.assert_allclose(exported["Anomaly_Score"], exported["GCN_Score"])

    def test_optional_early_stopping_restores_validation_checkpoint(self):
        fw = Framework(epochs=80, random_state=42, early_stopping_patience=5)
        fw.df_raw = pd.read_csv(ROOT / "datasets/iris.csv")
        fw.target_column = "class"
        fw.anomaly_values = ["anomaly"]
        with contextlib.redirect_stdout(io.StringIO()):
            fw.preprocess_data()
            fw.train_model()
            fw.get_anomaly_scores()
        self.assertGreaterEqual(fw.epochs_trained, 30)
        self.assertLessEqual(fw.epochs_trained, 80)
        self.assertTrue(np.isfinite(fw.best_val_loss))
        self.assertTrue(np.isfinite(fw.scores).all())

    def test_binary_categorical_shortcut_matches_exact_heom(self):
        rng = np.random.default_rng(17)
        fw = Framework(k_neighbors=3)
        fw.df_raw = pd.DataFrame({
            "value": rng.uniform(size=30),
            "kind": ["A", "B"] * 15,
            "class": ["normal"] * 30,
        })
        fw.target_column = "class"
        fw.anomaly_values = ["anomaly"]
        fw.preprocess_data()
        fw._compute_attribute_statistics()
        _, entropy = fw._compute_neighborhood_entropy()
        entropy_range = np.ptp(entropy)
        normalized = ((entropy - entropy.min()) / entropy_range
                      if entropy_range else np.zeros_like(entropy))
        augmented = np.column_stack((fw.X_gcn_np, normalized))

        fw.LARGE_KNN_THRESHOLD = 1000
        exact_i, exact_j = fw._find_knn_pairs_heom(augmented)
        fw.LARGE_KNN_THRESHOLD = 0
        shortcut_i, shortcut_j = fw._find_knn_pairs_heom(augmented)
        for node in range(len(fw.df_raw)):
            self.assertNotIn(node, shortcut_j[shortcut_i == node])
            self.assertEqual(set(exact_j[exact_i == node]),
                             set(shortcut_j[shortcut_i == node]))

    def test_exported_topk_ranks_evaluation_objects_only(self):
        fw = Framework()
        fw.scores = np.array([0.9, 0.8, 0.7, 0.6])
        fw.y_true = pd.Series([0, 1, 1, 0])
        fw.eval_mask = np.array([False, True, True, True])
        fw.best_threshold = 0.7
        with tempfile.TemporaryDirectory() as folder:
            fw.output_folder = folder
            fw.calculate_metrics_and_topk()
            topk = pd.read_csv(Path(folder) / "topk_metrics.csv")
        top_two = topk.loc[topk["Top_K"] == 2].iloc[0]
        self.assertEqual(top_two["Anomaly_Count_In_TopK"], 2)
        self.assertEqual(top_two["Precision"], 1.0)
        self.assertEqual(top_two["Recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
