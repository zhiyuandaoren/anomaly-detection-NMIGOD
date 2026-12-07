"""Evaluate archived large-data GCN scores on a common held-out protocol.

The historical metrics and tuned thresholds are ignored. No model is retrained.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "semi_supervised_reanalysis"
DATASETS = (
    ("NSL-KDD", "nsl_kdd", "r20"),
    ("CreditCard", "creditcard", "n200000"),
    ("Skin", "skin", "r20"),
    ("Covertype", "covertype", "n200000"),
    ("KDDCup99", "kddcup99", "r20"),
)
METHODS = (("NE-GCN", "NMIGOD"), ("GCN", "GCN"), ("GCN-LOF", "GCN-LOF"))
FIELDS = ("dataset", "source", "method", "n", "n_anomalies",
          "n_train", "n_validation", "n_evaluation", "labeled_anomalies",
          "inspection_count", "F1", "AUC", "AUPRC", "training_seconds",
          "score_source")


def evaluate():
    rows = []
    for title, dataset, size in DATASETS:
        original = pd.read_csv(ROOT / "data" / dataset / f"{size}.csv",
                               usecols=["label"])["label"].to_numpy(dtype=int)
        reference = None
        for method, folder in METHODS:
            source = RESULTS / folder / dataset / size
            info = json.loads((source / "run_info.json").read_text(encoding="utf-8"))
            if info.get("status") != "OK":
                raise ValueError(f"Incomplete archived run: {source}")
            frame = pd.read_csv(source / "detection_results.csv")
            if not np.array_equal(frame["Original_Index"].to_numpy(), np.arange(len(original))):
                raise ValueError(f"Object order changed: {source}")
            y = frame["True_Label"].to_numpy(dtype=int)
            if not np.array_equal(y, original):
                raise ValueError(f"Archived labels differ from source: {source}")
            split = frame["Split"].to_numpy()
            if set(split) != {"train", "val", "unlabeled"}:
                raise ValueError(f"Unexpected split categories: {source}")
            if reference is None:
                reference = split
            elif not np.array_equal(split, reference):
                raise ValueError(f"Methods used different splits: {source}")
            score_column = "GCN_Score" if method == "NE-GCN" else "Anomaly_Score"
            scores = frame[score_column].to_numpy(dtype=float)
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite anomaly scores: {source}")
            labeled = split != "unlabeled"
            evaluation = ~labeled
            if not (0 < y[evaluation].sum() < evaluation.sum()):
                raise ValueError(f"Both held-out classes required: {source}")
            n_inspect = math.ceil(y[labeled].sum() * evaluation.sum() / labeled.sum())
            heldout_scores = scores[evaluation]
            heldout_labels = y[evaluation]
            order = np.argsort(-heldout_scores, kind="stable")
            tp = int(heldout_labels[order[:n_inspect]].sum())
            f1 = 2 * tp / (n_inspect + int(heldout_labels.sum()))
            rows.append({
                "dataset": title, "source": f"{dataset}/{size}", "method": method,
                "n": len(y), "n_anomalies": int(y.sum()),
                "n_train": int((split == "train").sum()),
                "n_validation": int((split == "val").sum()),
                "n_evaluation": int(evaluation.sum()),
                "labeled_anomalies": int(y[labeled].sum()),
                "inspection_count": n_inspect,
                "F1": f1,
                "AUC": float(roc_auc_score(heldout_labels, heldout_scores)),
                "AUPRC": float(average_precision_score(heldout_labels, heldout_scores)),
                "training_seconds": float(info["elapsed_sec"]),
                "score_source": str(source / "detection_results.csv"),
            })
    return rows


def write_table(rows):
    bs = chr(92)
    end = bs * 2
    lines = [
        "% Generated from validated archived per-object scores by evaluate_saved_semisupervised.py.",
        bs + "begin{table*}[!t]", bs + "centering", bs + "small",
        bs + "caption{Separate large-data semi-supervised comparison on one archived seed-42 split. F1 uses the labeled anomaly prevalence as the held-out inspection budget; AUPRC is average precision.}",
        bs + "label{tab:large_semi}",
        bs + "begin{tabular}{llrccc}", bs + "toprule",
        "Dataset & Method & Objects & F1 & AUC & AUPRC " + end,
        bs + "midrule",
    ]
    for index, row in enumerate(rows):
        if index and index % len(METHODS) == 0:
            lines.append(bs + "addlinespace[2pt]")
        name = row["dataset"] if index % len(METHODS) == 0 else ""
        lines.append(f"{name} & {row['method']} & {row['n']:,} & "
                     f"{row['F1']:.4f} & {row['AUC']:.4f} & {row['AUPRC']:.4f} " + end)
    lines.extend([bs + "bottomrule", bs + "end{tabular}", bs + "end{table*}", ""])
    (OUT / "paper_large_semi.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    rows = evaluate()
    if len(rows) != len(DATASETS) * len(METHODS):
        raise ValueError("Incomplete semi-supervised comparison")
    with (OUT / "per_run.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_table(rows)
    for row in rows:
        print(f"{row['dataset']:12} {row['method']:7} n={row['n']:6} "
              f"F1={row['F1']:.4f} AUC={row['AUC']:.4f} "
              f"AUPRC={row['AUPRC']:.4f}", flush=True)


if __name__ == "__main__":
    main()
