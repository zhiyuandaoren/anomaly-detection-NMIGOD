"""Run the current three GCN methods on matched 50k-object large-data samples."""

import argparse
import contextlib
import csv
import gc
import io
import json
import math
import time
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from crossfit_eval import load_detector, outer_split, set_split
from run_multiseed import GCN_KW


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "large_scale_benchmark" / "data"
OUT = ROOT / "results_large_semi_current"
SIZE = 50_000
SOURCE = {
    "nsl_kdd": "r20",
    "creditcard": "n200000",
    "skin": "r20",
    "covertype": "n200000",
    "kddcup99": "r20",
}
METHODS = ("NMIGOD", "GCN", "GCN-LOF")
SEEDS = (42, 7, 123)
FIELDS = ("method", "dataset", "seed", "n", "n_anomalies", "n_labeled",
          "n_evaluation", "inspection_count", "F1", "AUC", "AUPRC",
          "elapsed_seconds")


def prepared(dataset):
    folder = OUT / "prepared"
    path = folder / f"{dataset}_n{SIZE}.csv"
    if not path.exists():
        source = DATA / dataset / (SOURCE[dataset] + ".csv")
        frame = pd.read_csv(source, low_memory=False)
        if len(frame) < SIZE or "label" not in frame:
            raise ValueError(f"Invalid source data: {source}")
        chosen, _ = train_test_split(np.arange(len(frame)), train_size=SIZE,
                                     stratify=frame["label"], random_state=2026)
        folder.mkdir(parents=True, exist_ok=True)
        frame.iloc[np.sort(chosen)].to_csv(path, index=False)
    frame = pd.read_csv(path, low_memory=False)
    if len(frame) != SIZE:
        raise ValueError(f"Bad prepared sample: {path}")
    return frame


def run_one(method, dataset, seed, force=False):
    folder = OUT / method / f"seed{seed}" / dataset
    result = folder / "metrics.json"
    score_file = folder / "scores.csv"
    if result.exists() and score_file.exists() and not force:
        cached = json.loads(result.read_text(encoding="utf-8"))
        if cached.get("protocol") == "large_semi_current_v1":
            return cached

    data = prepared(dataset)
    raw_y = data["label"].to_numpy(dtype=int)
    labeled, evaluation = outer_split(raw_y, seed)
    if not (0 < raw_y[labeled].sum() < len(labeled)):
        raise ValueError(f"Both training classes required: {dataset} seed{seed}")
    params = dict(GCN_KW)
    if method == "GCN-LOF":
        params.update(lof_neighbors=10, alpha=0.5, beta=1.0)
    model = load_detector(method)(random_state=seed, **params)
    model.df_raw = data
    model.target_column = "label"
    model.anomaly_values = ["1"]
    model.output_folder = str(folder)
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()) as captured:
        model.preprocess_data()
        if not np.array_equal(model.y_true.to_numpy(dtype=int), raw_y):
            raise ValueError(f"Label order changed: {method} {dataset}")
        model._split_data = MethodType(
            lambda self: set_split(self, labeled, np.empty(0, dtype=int), evaluation),
            model)
        model.train_model()
    model.model.eval()
    with torch.no_grad():
        if method == "NMIGOD":
            logits, _ = model.model(model.X_gcn_tensor, model.norm_adj)
            scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        else:
            logits, _ = model.model(model.X_tensor, model.adj_norm)
            scores = (torch.sigmoid(logits) if method == "GCN-LOF" else
                      torch.softmax(logits, dim=1)[:, 1]).cpu().numpy()
    elapsed = time.perf_counter() - start
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) != SIZE or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores: {method} {dataset} seed{seed}")
    budget = math.ceil(raw_y[labeled].sum() * len(evaluation) / len(labeled))
    heldout_scores = scores[evaluation]
    heldout_y = raw_y[evaluation]
    ranked = np.argsort(-heldout_scores, kind="stable")
    tp = int(heldout_y[ranked[:budget]].sum())
    row = {
        "protocol": "large_semi_current_v1", "method": method,
        "dataset": dataset, "seed": seed, "n": SIZE,
        "n_anomalies": int(raw_y.sum()), "n_labeled": len(labeled),
        "n_evaluation": len(evaluation), "inspection_count": budget,
        "F1": 2 * tp / (budget + int(heldout_y.sum())),
        "AUC": float(roc_auc_score(heldout_y, heldout_scores)),
        "AUPRC": float(average_precision_score(heldout_y, heldout_scores)),
        "elapsed_seconds": elapsed, "parameters": params,
        "sample_source": str(DATA / dataset / (SOURCE[dataset] + ".csv")),
    }
    folder.mkdir(parents=True, exist_ok=True)
    with score_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Original_Index", "Anomaly_Score", "True_Label", "Split"))
        labeled_mask = np.zeros(SIZE, dtype=bool)
        labeled_mask[labeled] = True
        writer.writerows((int(i), float(scores[i]), int(raw_y[i]),
                          "train" if labeled_mask[i] else "unlabeled")
                         for i in range(SIZE))
    result.write_text(json.dumps(row, indent=2), encoding="utf-8")
    (folder / "training.log").write_text(captured.getvalue(), encoding="utf-8")
    del model, data
    gc.collect()
    return row


def summarize():
    expected = {(method, dataset, seed) for method in METHODS
                for dataset in SOURCE for seed in SEEDS}
    rows = [json.loads(path.read_text(encoding="utf-8"))
            for path in OUT.glob("*/seed*/*/metrics.json")
            if json.loads(path.read_text(encoding="utf-8")).get("seed") in SEEDS]
    keys = {(row["method"], row["dataset"], row["seed"]) for row in rows}
    if len(rows) != len(keys):
        raise ValueError("Duplicate runs")
    if keys != expected:
        print(f"Partial current-method results: {len(keys)}/{len(expected)}", flush=True)
        return
    rows.sort(key=lambda row: (list(SOURCE).index(row["dataset"]),
                               METHODS.index(row["method"]), row["seed"]))
    with (OUT / "per_run.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({key: row[key] for key in FIELDS} for row in rows)
    print("Completed all current-method large-data runs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--datasets", nargs="+", choices=SOURCE, default=SOURCE)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for dataset in args.datasets:
        for method in args.methods:
            for seed in args.seeds:
                print(f"Running {dataset} {method} seed={seed}", flush=True)
                row = run_one(method, dataset, seed, args.force)
                print(f"{dataset} {method}: F1={row['F1']:.4f} AUC={row['AUC']:.4f} "
                      f"AUPRC={row['AUPRC']:.4f} elapsed={row['elapsed_seconds']:.1f}s",
                      flush=True)
    summarize()


if __name__ == "__main__":
    main()
