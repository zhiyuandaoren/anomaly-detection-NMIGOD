"""Evaluate label-free scores on the same held-out splits as graph models."""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_multiseed import DATASETS, FILE_MAP, SEEDS


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results_original_ratio_baselines"
DATA = ROOT / "datasets_original_ratio"
OUT = ROOT / "results_original_ratio_baselines"
METHODS = ("NIEOD", "ADFNR", "DASOD")


def main():
    per_run = []
    dataset_means = []
    for method in METHODS:
        for dataset in DATASETS:
            score_path = INPUT / method / "one_run" / dataset / "detection_results.csv"
            if not score_path.exists():
                continue
            scored = pd.read_csv(score_path)
            scores = scored["Anomaly_Score"].to_numpy(dtype=float)
            labels = scored["True_Label"].to_numpy(dtype=int)
            if len(scores) != len(labels) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid scores: {method} {dataset}")
            rows = []
            for seed in SEEDS:
                indices = np.arange(len(labels))
                train = np.empty(0, dtype=int)
                from sklearn.model_selection import train_test_split
                train, heldout = train_test_split(indices, test_size=0.8,
                                                   random_state=seed,
                                                   stratify=labels)
                budget = max(1, math.ceil(int(labels[train].sum()) *
                                           len(heldout) / len(train)))
                y = labels[heldout]
                pred = np.zeros(len(y), dtype=int)
                pred[np.argsort(-scores[heldout], kind="stable")[:budget]] = 1
                row = {"method": method, "dataset": dataset, "seed": seed,
                       "score_file": str(score_path),
                       "F1_at_B": float(f1_score(y, pred, zero_division=0)),
                       "AUC": float(roc_auc_score(y, scores[heldout])),
                       "AP": float(average_precision_score(y, scores[heldout])),
                       "budget": budget, "evaluation_anomaly_ratio": float(y.mean())}
                rows.append(row)
                per_run.append(row)
            dataset_means.append({"method": method, "dataset": dataset,
                                  **{m: float(np.mean([r[m] for r in rows]))
                                     for m in ("F1_at_B", "AUC", "AP")}})

    fields = list(per_run[0])
    with (OUT / "unsupervised_per_run.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(per_run)
    macro = []
    for method in METHODS:
        group = [r for r in dataset_means if r["method"] == method]
        if group:
            macro.append({"method": method, "datasets": len(group),
                          **{m: float(np.mean([r[m] for r in group]))
                             for m in ("F1_at_B", "AUC", "AP")}})
    with (OUT / "unsupervised_dataset_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dataset_means[0])); w.writeheader(); w.writerows(dataset_means)
    with (OUT / "unsupervised_macro_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(macro[0])); w.writeheader(); w.writerows(macro)
    print(json.dumps(macro, indent=2))


if __name__ == "__main__":
    main()
