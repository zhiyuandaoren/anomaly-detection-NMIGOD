"""Independently audit size-sweep inputs, splits, and metrics."""
import argparse
import contextlib
import hashlib
import io
import json
from types import MethodType

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

import run_large_size_sweep_20261126 as study


def check_cached_fit():
    """Compare fresh cached-graph training to each original detector end to end."""
    frame = study.prepared("campaign", study.SAMPLE_SIZES["campaign"]).iloc[:256].copy().reset_index(drop=True)
    y = frame.label.to_numpy(dtype=int)
    labeled, evaluation = study.split_masks(y, 42)
    torch.set_num_threads(1)
    # Both implementations must use the same CPU random stream for this check.
    actual_cuda_available = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    checks = []
    try:
        for method in study.METHODS:
            params = dict(study.PARAMS)
            if method == "NE-GCN":
                params["propagation_mode"] = "retain075"
            elif method == "GCN-LOF":
                params.update(lof_neighbors=10, alpha=.5, beta=1.)
            detector = study.load_module(method).AnomalyDetectionFramework(random_state=42, **params)
            detector.df_raw, detector.target_column, detector.anomaly_values = frame, "label", ["1"]
            with contextlib.redirect_stdout(io.StringIO()):
                detector.preprocess_data()
                detector._split_data = MethodType(lambda self: study.inject_split(self, labeled, evaluation), detector)
                detector.train_model()
            x = detector.X_gcn_tensor if method == "NE-GCN" else detector.X_tensor
            graph = detector.norm_adj if method == "NE-GCN" else detector.adj_norm
            detector.model.eval()
            with torch.no_grad():
                logits, _ = detector.model(x, graph)
                reference = (torch.sigmoid(logits) if method == "GCN-LOF" else torch.softmax(logits, dim=1)[:, 1]).numpy()
            content = {"x": x, "graph": graph}
            if method == "GCN-LOF":
                content["lof_scores"] = detector.model.lof_scores
            actual, _ = study.train_scores(method, content, y, labeled, 42)
            delta = float(np.max(np.abs(reference - actual)))
            assert np.allclose(reference, actual, atol=1e-7, rtol=1e-6), (method, delta)
            checks.append({"method": method, "max_score_difference": delta, "objects": len(frame), "epochs": 200})
            print(f"Original detector versus cached training: {method} max difference {delta}", flush=True)
    finally:
        torch.cuda.is_available = actual_cuda_available
    path = study.OUT / "cached_fit_verification.json"
    path.write_text(json.dumps(checks, indent=2), encoding="utf-8")


def audit(require_complete=True):
    expected = {(method, ds, size, seed) for ds, size in study.SAMPLE_SIZES.items()
                for method in study.METHODS for seed in study.SEEDS}
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in study.OUT.glob("*/seed*/*/n*/metrics.json")]
    actual = {(r["method"], r["dataset"], r["size"], r["seed"]) for r in rows}
    assert len(rows) == len(actual) and actual <= expected
    if require_complete:
        assert actual == expected, f"Missing {len(expected - actual)} runs"
    input_count = 0
    source_hashes = {}
    for ds in study.DATASETS:
        source_labels = pd.read_csv(study.SOURCE_FILES[ds], usecols=["label"]).label.to_numpy(dtype=int)
        source_hashes[ds] = hashlib.sha256(study.SOURCE_FILES[ds].read_bytes()).hexdigest()
        previous = np.empty(0, dtype=int)
        for size in study.SIZES:
            if study.SAMPLE_SIZES[ds] != size:
                continue
            path = study.OUT / "prepared" / f"{ds}_n{size}.csv"
            if not path.exists():
                continue
            data = pd.read_csv(path)
            indices = np.load(path.with_name(path.stem + "_source_indices.npy"))
            assert len(indices) == size == len(data)
            assert indices.min() >= 0 and indices.max() < len(source_labels)
            assert (np.diff(indices) > 0).all() and np.isin(previous, indices).all()
            previous = indices
            assert data.label.mean() <= .1 + 1e-12
            expected_anomalies = int(round(size * min(.1, source_labels.mean())))
            assert int(data.label.sum()) == expected_anomalies
            assert np.array_equal(indices, study.chosen_source_indices(source_labels, ds, size))
            pd.testing.assert_frame_equal(data, study.read_source_rows(ds, indices),
                                          check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12)
            input_count += 1
        del source_labels
    for row in rows:
        method, ds, size, seed = row["method"], row["dataset"], row["size"], row["seed"]
        sample = study.OUT / "prepared" / f"{ds}_n{size}.csv"
        assert hashlib.sha256(sample.read_bytes()).hexdigest() == row["sample_sha256"]
        assert source_hashes[ds] == row["source_sha256"]
        y = pd.read_csv(sample, usecols=["label"]).label.to_numpy(dtype=int)
        labeled, evaluation = study.split_masks(y, seed)
        assert row["n_labeled"] == len(labeled) == size // 5
        assert row["n_evaluation"] == len(evaluation) == size * 4 // 5
        assert row["n_anomalies"] == int(y.sum())
        path = study.OUT / method / f"seed{seed}" / ds / f"n{size}" / "scores.csv"
        scores = pd.read_csv(path, float_precision="round_trip")
        assert np.array_equal(scores.Original_Index.to_numpy(), np.arange(size))
        assert np.array_equal(scores.True_Label.to_numpy(), y)
        assert np.array_equal(np.flatnonzero(scores.Split.eq("train")), labeled)
        assert np.array_equal(np.flatnonzero(scores.Split.eq("unlabeled")), evaluation)
        values = scores.Anomaly_Score.to_numpy()
        assert np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()
        budget = (int(y[labeled].sum()) * len(evaluation) + len(labeled) - 1) // len(labeled)
        assert budget == row["inspection_count"]
        pred = np.zeros(len(evaluation), dtype=int)
        pred[np.argsort(-values[evaluation], kind="stable")[:budget]] = 1
        calculated = {"F1": f1_score(y[evaluation], pred),
                      "AUC": roc_auc_score(y[evaluation], values[evaluation]),
                      "AUPRC": average_precision_score(y[evaluation], values[evaluation])}
        for metric, value in calculated.items():
            assert abs(value - row[metric]) < 1e-12, (method, ds, size, seed, metric)
        for parameter, value in study.PARAMS.items():
            assert row["parameters"][parameter] == value
        if method == "NE-GCN":
            assert row["parameters"]["propagation_mode"] == "retain075"
    result = {"completed_runs": len(rows), "expected_runs": len(expected),
              "source_inputs_verified": input_count,
              "metrics_recomputed_from_scores": True,
              "matched_source_rows_and_splits": True,
              "complete": actual == expected}
    (study.OUT / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached-fit", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.cached_fit:
        check_cached_fit()
    else:
        audit(not args.allow_partial)
