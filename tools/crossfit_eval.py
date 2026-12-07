"""Evaluate supervised GCN scores with out-of-fold threshold calibration.

The outer stratified split reserves 80% of objects for evaluation. Within the
20% labeled set, four stratified folds produce predictions for nodes whose
labels were excluded from that fold's training loss. The OOF predictions select
a top-fraction threshold; a final model is fitted with all 20% labeled nodes.
When fewer than ten labeled anomalies are available, the predeclared fallback
uses the observed labeled prevalence.

All feature and graph computations remain transductive, matching the original
detectors. Evaluation labels are used only to write metrics after selection.
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

from run_multiseed import DATASETS, FILE_MAP, GCN_KW, SEEDS


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "GCN": ("GCN/detector.py", dict(GCN_KW)),
    "GCN-LOF": ("GCN-LOF/detector.py", dict(GCN_KW, lof_neighbors=10)),
    "NMIGOD": ("NE_GCN/detector.py", dict(GCN_KW)),
}
GRID = list(range(1, 11)) + list(range(15, 51, 5)) + list(range(60, 101, 10))
MIN_TUNING_POSITIVES = 10


def load_detector(method):
    relative_path, _ = MODELS[method]
    spec = importlib.util.spec_from_file_location(
        "crossfit_" + method.replace("-", "_"), ROOT / relative_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AnomalyDetectionFramework


def outer_split(y, seed, labeled_ratio=0.2):
    """Use the same outer split construction as the published five-seed runs."""
    indices = np.arange(len(y))
    try:
        labeled, evaluation = train_test_split(
            indices, test_size=1.0 - labeled_ratio, random_state=seed,
            stratify=y,
        )
    except ValueError:
        labeled, evaluation = train_test_split(
            indices, test_size=1.0 - labeled_ratio, random_state=seed,
        )
    return np.sort(labeled), np.sort(evaluation)


def set_split(fw, train_idx, heldout_idx, evaluation_idx):
    """Inject fixed masks before a detector's existing train_model call."""
    n = len(fw.y_true)
    fw.train_mask = np.zeros(n, dtype=bool)
    fw.val_mask = np.zeros(n, dtype=bool)
    fw.test_mask = np.zeros(n, dtype=bool)
    fw.unlabeled_mask = np.zeros(n, dtype=bool)
    fw.train_mask[train_idx] = True
    fw.val_mask[heldout_idx] = True
    fw.unlabeled_mask[evaluation_idx] = True
    fw.eval_mask = fw.unlabeled_mask
    fw.labeled_mask = fw.train_mask | fw.val_mask
    assert not np.any(fw.train_mask & fw.val_mask)
    assert not np.any(fw.labeled_mask & fw.eval_mask)


def top_fraction_rank(scores):
    """Stable rank divided by all-node count; smaller means more anomalous."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = (np.arange(len(order)) + 1) / len(order)
    return ranks


def train_scores(detector_cls, method, data, seed, epochs,
                 train_idx, heldout_idx, evaluation_idx):
    kwargs = dict(MODELS[method][1])
    kwargs["epochs"] = epochs
    fw = detector_cls(random_state=seed, **kwargs)
    fw.df_raw = data.copy()
    fw.target_column = "class"
    fw.anomaly_values = ["anomaly"]
    with contextlib.redirect_stdout(io.StringIO()):
        fw.preprocess_data()
        fw._split_data = MethodType(
            lambda self: set_split(self, train_idx, heldout_idx, evaluation_idx),
            fw,
        )
        fw.train_model()
    fw.model.eval()
    with torch.no_grad():
        if method == "NMIGOD":
            logits, _ = fw.model(fw.X_gcn_tensor, fw.norm_adj)
        else:
            logits, _ = fw.model(fw.X_tensor, fw.adj_norm)
        if method == "GCN-LOF":
            gcn = torch.sigmoid(logits).cpu().numpy()
        else:
            gcn = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    # Class 1 is the anomaly class. Never flip score direction using labels.
    gcn = np.asarray(gcn, dtype=float)
    if not np.isfinite(gcn).all():
        raise ValueError("Non-finite detector score")
    return gcn, fw.y_true.to_numpy(dtype=int)


def calibrate(method, folds, labeled, y):
    """Use only OOF labeled predictions to select the top fraction."""
    n_pos = int(y[labeled].sum())
    prevalence = n_pos / len(labeled)
    if n_pos < MIN_TUNING_POSITIVES:
        return prevalence, {"mode": "rare_fallback",
                            "labeled_positives": n_pos, "folds": 0}

    oof_gcn = np.full(len(y), np.nan)
    for heldout, gcn in folds:
        oof_gcn[heldout] = gcn[heldout]
    if not np.isfinite(oof_gcn[labeled]).all():
        raise AssertionError("Incomplete OOF predictions")

    ranks = np.full(len(y), np.nan)
    for heldout, gcn in folds:
        ranks[heldout] = top_fraction_rank(gcn)[heldout]
    if not np.isfinite(ranks[labeled]).all():
        raise AssertionError("Incomplete OOF ranks")
    best_f1, best_fraction = -1.0, GRID[0] / 100
    for percentage in GRID:
        fraction = percentage / 100
        predicted = (ranks[labeled] <= fraction).astype(int)
        value = f1_score(y[labeled], predicted, zero_division=0)
        if value > best_f1:
            best_f1, best_fraction = value, fraction
    return best_fraction, {
        "mode": "stratified_oof", "folds": len(folds),
        "labeled_positives": n_pos, "oof_f1": best_f1,
    }


def evaluate(y, evaluation, scores, predicted):
    yy, ss, pp = y[evaluation], scores[evaluation], predicted[evaluation]
    return {
        "F1": float(f1_score(yy, pp, zero_division=0)),
        "AUC": float(roc_auc_score(yy, ss)) if 0 < yy.sum() < len(yy) else None,
        "AUPRC": float(average_precision_score(yy, ss)) if yy.sum() > 0 else None,
        "Precision": float(precision_score(yy, pp, zero_division=0)),
        "Recall": float(recall_score(yy, pp, zero_division=0)),
    }


def run_one(method, seed, dataset, epochs, output_root, force=False):
    out_dir = output_root / method / f"seed{seed}" / dataset
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists() and (out_dir / "detection_results.csv").exists() and not force:
        cached = json.loads(metrics_path.read_text(encoding="utf-8"))
        if (cached.get("protocol") == "gcn_only_v1"
                and cached.get("method") == method
                and cached.get("seed") == seed
                and cached.get("dataset") == dataset
                and cached.get("epochs") == epochs):
            return cached
    source = ROOT / "datasets" / FILE_MAP.get(dataset, dataset + ".csv")
    data = pd.read_csv(source)
    detector_cls = load_detector(method)
    # Preprocess once before the split to get the same anomaly mapping as the
    # existing experiment. No labels from the evaluation set enter calibration.
    initial = detector_cls(random_state=seed, **MODELS[method][1])
    initial.df_raw = data.copy()
    initial.target_column = "class"
    initial.anomaly_values = ["anomaly"]
    with contextlib.redirect_stdout(io.StringIO()):
        initial.preprocess_data()
    y = initial.y_true.to_numpy(dtype=int)
    labeled, evaluation = outer_split(y, seed)
    positives = int(y[labeled].sum())
    negatives = len(labeled) - positives
    if positives == 0 or negatives == 0:
        raise ValueError(f"Both classes required among labeled objects: {dataset} seed{seed}")

    folds = []
    if positives >= MIN_TUNING_POSITIVES:
        n_folds = min(4, positives, negatives)
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold_no, (train_rel, heldout_rel) in enumerate(splitter.split(labeled, y[labeled])):
            train_idx, heldout_idx = labeled[train_rel], labeled[heldout_rel]
            gcn, fold_y = train_scores(
                detector_cls, method, data, seed + 1000 * (fold_no + 1), epochs,
                train_idx, heldout_idx, evaluation,
            )
            if not np.array_equal(fold_y, y):
                raise AssertionError("Label order changed across folds")
            folds.append((heldout_idx, gcn))
    fraction, audit = calibrate(method, folds, labeled, y)

    gcn, final_y = train_scores(
        detector_cls, method, data, seed, epochs, labeled,
        np.array([], dtype=int), evaluation,
    )
    if not np.array_equal(final_y, y):
        raise AssertionError("Label order changed in final fit")
    scores = gcn
    order = np.argsort(-scores, kind="stable")
    n_top = max(1, int(math.ceil(fraction * len(scores))))
    predicted = np.zeros(len(scores), dtype=int)
    predicted[order[:n_top]] = 1
    fixed_top = max(1, (positives * len(scores) + len(labeled) - 1) // len(labeled))
    fixed_predicted = np.zeros(len(scores), dtype=int)
    fixed_predicted[order[:fixed_top]] = 1
    fixed_f1 = float(f1_score(y[evaluation], fixed_predicted[evaluation],
                              zero_division=0))
    result = {
        "protocol": "gcn_only_v1", "method": method, "seed": seed,
        "dataset": dataset, "epochs": epochs, "n_labeled": len(labeled),
        "n_evaluation": len(evaluation),
        "n_labeled_positives": positives,
        "top_fraction": fraction, "n_top": n_top, **audit,
        "fixed_prevalence_f1": fixed_f1,
        **evaluate(y, evaluation, scores, predicted),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    split = np.full(len(y), "unlabeled", dtype=object)
    split[labeled] = "train"
    pd.DataFrame({
        "Original_Index": np.arange(len(y)), "Anomaly_Score": scores,
        "GCN_Score": gcn,
        "Detection_Result": predicted, "True_Label": y, "Split": split,
    }).to_csv(out_dir / "detection_results.csv", index=False)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--output", type=Path, default=ROOT / "results_crossfit_gcn_only")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    rows = []
    for method in args.methods:
        for seed in args.seeds:
            for dataset in args.datasets:
                row = run_one(method, seed, dataset, args.epochs, args.output, args.force)
                rows.append(row)
                print(f"{method} seed{seed} {dataset}: F1={row['F1']:.4f} "
                      f"AUC={row['AUC'] if row['AUC'] is not None else float('nan'):.4f} "
                      f"top={row['top_fraction']:.3f} "
                      f"mode={row['mode']}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    # Include previous matching runs when a long experiment is resumed in parts.
    all_rows = []
    for path in sorted(args.output.glob("*/seed*/*/metrics.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("protocol") == "gcn_only_v1" and row.get("epochs") == args.epochs:
            all_rows.append(row)
    with (args.output / "per_run.csv").open("w", newline="", encoding="utf-8") as stream:
        fieldnames = list(dict.fromkeys(key for row in all_rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    main()
