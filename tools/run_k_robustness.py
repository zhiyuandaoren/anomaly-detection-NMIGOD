"""Evaluate NE-GCN neighbor counts with the current held-out protocol.

Only k changes. The k=10 runs are repeated in the same batch as the
robustness variants so that every comparison uses the current detector code.
"""

import argparse
import contextlib
import csv
import io
import json
import statistics
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch

from crossfit_eval import load_detector, outer_split, set_split
from run_multiseed import DATASETS, FILE_MAP, GCN_KW, SEEDS
from score_metrics import rank_metrics, top_f1


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_k_robustness"
KS = (5, 10, 15, 20)
FIELDS = ("k", "dataset", "seed", "n_labeled", "n_evaluation",
          "n_labeled_anomalies", "inspection_count", "F1", "AUC", "AUPRC")


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_one(k, dataset, seed, force=False):
    folder = OUT / f"k{k}" / f"seed{seed}" / dataset
    metrics_path = folder / "metrics.json"
    scores_path = folder / "scores.csv"
    if metrics_path.exists() and scores_path.exists() and not force:
        cached = json.loads(metrics_path.read_text(encoding="utf-8"))
        if cached.get("protocol") == "heldout_k_robustness_v1" and cached.get("k") == k:
            changed = False
            for metric in ("F1", "AUC", "AUPRC"):
                value = cached[metric]
                if not np.isfinite(value) or value < -1e-12 or value > 1 + 1e-12:
                    raise ValueError(f"Invalid cached {metric}: {metrics_path}")
                clipped = float(np.clip(value, 0, 1))
                changed |= clipped != value
                cached[metric] = clipped
            if changed:
                metrics_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
            return cached

    source = ROOT / "datasets" / FILE_MAP.get(dataset, dataset + ".csv")
    params = dict(GCN_KW, k_neighbors=k)
    model = load_detector("NMIGOD")(random_state=seed, **params)
    model.df_raw = pd.read_csv(source)
    model.target_column = "class"
    model.anomaly_values = ["anomaly"]
    model.output_folder = str(folder)
    with contextlib.redirect_stdout(io.StringIO()):
        model.preprocess_data()
        y = model.y_true.to_numpy(dtype=int)
        labeled, evaluation = outer_split(y, seed)
        model._split_data = MethodType(
            lambda self: set_split(self, labeled, np.empty(0, dtype=int), evaluation), model)
        model.train_model()
    model.model.eval()
    with torch.no_grad():
        logits, _ = model.model(model.X_gcn_tensor, model.norm_adj)
        scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy().astype(float)
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite scores: k={k} {dataset} seed{seed}")

    n_labeled_anomalies = int(y[labeled].sum())
    count = (n_labeled_anomalies * len(evaluation) + len(labeled) - 1) // len(labeled)
    auc, auprc = rank_metrics(scores[evaluation].tolist(), y[evaluation].tolist())
    auc, auprc = float(np.clip(auc, 0, 1)), float(np.clip(auprc, 0, 1))
    row = {
        "protocol": "heldout_k_robustness_v1", "parameters": params,
        "k": k, "dataset": dataset, "seed": seed,
        "n_labeled": len(labeled), "n_evaluation": len(evaluation),
        "n_labeled_anomalies": n_labeled_anomalies, "inspection_count": count,
        "F1": top_f1(scores[evaluation].tolist(), y[evaluation].tolist(), count),
        "AUC": auc, "AUPRC": auprc,
    }
    folder.mkdir(parents=True, exist_ok=True)
    labeled_set = set(labeled)
    write_csv(scores_path,
              ({"Original_Index": i, "Anomaly_Score": score, "True_Label": label,
                "Split": "train" if i in labeled_set else "unlabeled"}
               for i, (score, label) in enumerate(zip(scores, y))),
              ("Original_Index", "Anomaly_Score", "True_Label", "Split"))
    metrics_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def summarize():
    rows = [json.loads(path.read_text(encoding="utf-8"))
            for path in OUT.glob("k*/seed*/*/metrics.json")]
    rows = [row for row in rows if row.get("protocol") == "heldout_k_robustness_v1"]
    expected = {(k, dataset, seed) for k in KS for dataset in DATASETS for seed in SEEDS}
    found = [(row["k"], row["dataset"], row["seed"]) for row in rows]
    if len(found) != len(set(found)):
        raise ValueError("Duplicate robustness runs")
    if set(found) != expected:
        print(f"Partial results: {len(found)}/{len(expected)} runs", flush=True)
        return
    rows.sort(key=lambda row: (row["k"], DATASETS.index(row["dataset"]), SEEDS.index(row["seed"])))
    write_csv(OUT / "per_run.csv", ({key: row[key] for key in FIELDS} for row in rows), FIELDS)
    dataset_rows = []
    for k in KS:
        for dataset in DATASETS:
            group = [row for row in rows if row["k"] == k and row["dataset"] == dataset]
            dataset_rows.append({"k": k, "dataset": dataset,
                                 **{metric: statistics.mean(row[metric] for row in group)
                                    for metric in ("F1", "AUC", "AUPRC")}})
    write_csv(OUT / "dataset_summary.csv", dataset_rows,
              ("k", "dataset", "F1", "AUC", "AUPRC"))
    macro = [{"k": k, **{metric: statistics.mean(
        row[metric] for row in dataset_rows if row["k"] == k)
        for metric in ("F1", "AUC", "AUPRC")}} for k in KS]
    write_csv(OUT / "macro_summary.csv", macro, ("k", "F1", "AUC", "AUPRC"))
    for row in macro:
        print(f"k={row['k']}: F1={row['F1']:.4f} AUC={row['AUC']:.4f} "
              f"AUPRC={row['AUPRC']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ks", nargs="+", type=int, choices=KS, default=KS)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for k in args.ks:
        for seed in args.seeds:
            for dataset in args.datasets:
                row = run_one(k, dataset, seed, args.force)
                print(f"k={k} seed={seed} {dataset}: F1={row['F1']:.4f} "
                      f"AUC={row['AUC']:.4f} AUPRC={row['AUPRC']:.4f}", flush=True)
    summarize()


if __name__ == "__main__":
    main()
