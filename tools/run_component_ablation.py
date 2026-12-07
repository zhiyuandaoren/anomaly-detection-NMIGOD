"""Controlled NE-GCN ablations on the paper's five held-out splits.

The full model is the independently rerun k=10 reference. Other variants use
the same prepared input, 20% labeled split, GCN settings, and initialization
seed. No evaluation labels enter graph construction or model selection.
"""

import argparse
import contextlib
import csv
import io
import json
import statistics
import time
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch

from crossfit_eval import load_detector, outer_split, set_split
from run_multiseed import DATASETS, FILE_MAP, GCN_KW, SEEDS
from score_metrics import rank_metrics, top_f1


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_component_ablation"
VARIANTS = {
    "full": {},
    "no_entropy_node": {"ne_node_feature": False},
    "no_entropy_distance": {"ne_candidate_distance": False},
    "uniform_same_graph": {"edge_weight_mode": "uniform"},
    "keep_all_candidates": {"preserve_nonpositive_edges": True},
    "radius_half_sigma": {"radius_mode": "half_sigma"},
    "radius_sigma": {"radius_mode": "sigma"},
    "distance_heom": {"use_ne_augment": False,
                      "prune_nmi_edges": False},
    "distance_euclidean": {"use_ne_augment": False,
                           "prune_nmi_edges": False,
                           "use_heom_distance": False},
}
TABLE_NAMES = {
    "full": "Full NE-GCN",
    "no_entropy_node": "No NE node feature",
    "no_entropy_distance": "No NE in $k$NN",
    "uniform_same_graph": "Unit weights, same graph",
    "keep_all_candidates": "Keep all candidate edges",
    "radius_half_sigma": "Fixed $\\sigma/2$ radius",
    "radius_sigma": "Fixed $\\sigma$ radius",
    "distance_heom": "HEOM on $X$, unit weights",
    "distance_euclidean": "Euclidean on $X$, unit weights",
}
METRICS = ("F1", "AUC", "AUPRC")


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def reference(dataset, seed):
    folder = ROOT / "results_k_robustness" / "k10" / f"seed{seed}" / dataset
    row = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if row.get("protocol") != "heldout_k_robustness_v1":
        raise ValueError(f"Unexpected reference protocol: {folder}")
    scores = pd.read_csv(folder / "scores.csv")
    y = scores["True_Label"].to_numpy(dtype=int)
    labeled, evaluation = outer_split(y, seed)
    if not np.array_equal(np.flatnonzero(scores["Split"].eq("train")), labeled):
        raise ValueError(f"Reference train split changed: {folder}")
    if not np.array_equal(np.flatnonzero(scores["Split"].eq("unlabeled")), evaluation):
        raise ValueError(f"Reference evaluation split changed: {folder}")
    return row, y, labeled, evaluation


def run_one(variant, dataset, seed, force=False):
    ref, y, labeled, evaluation = reference(dataset, seed)
    if variant == "full":
        return {"variant": variant, "dataset": dataset, "seed": seed,
                "n_labeled_anomalies": int(y[labeled].sum()),
                "F1": ref["F1"], "AUC": ref["AUC"], "AUPRC": ref["AUPRC"],
                "runtime_seconds": None}
    folder = OUT / variant / f"seed{seed}" / dataset
    metrics_path = folder / "metrics.json"
    scores_path = folder / "scores.csv"
    if metrics_path.exists() and scores_path.exists() and not force:
        saved = json.loads(metrics_path.read_text(encoding="utf-8"))
        if saved.get("protocol") == "heldout_component_ablation_v1":
            return saved

    params = dict(GCN_KW, **VARIANTS[variant])
    model = load_detector("NMIGOD")(random_state=seed, **params)
    source = ROOT / "datasets" / FILE_MAP.get(dataset, dataset + ".csv")
    model.df_raw = pd.read_csv(source)
    model.target_column = "class"
    model.anomaly_values = ["anomaly"]
    model.output_folder = str(folder)
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        model.preprocess_data()
        if not np.array_equal(model.y_true.to_numpy(dtype=int), y):
            raise ValueError(f"Prepared labels differ from reference: {dataset}")
        model._split_data = MethodType(
            lambda self: set_split(self, labeled, np.empty(0, dtype=int), evaluation), model)
        model.train_model()
    model.model.eval()
    with torch.no_grad():
        logits, _ = model.model(model.X_gcn_tensor, model.norm_adj)
        scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy().astype(float)
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite scores: {variant} {dataset} seed{seed}")
    count = (int(y[labeled].sum()) * len(evaluation) + len(labeled) - 1) // len(labeled)
    auc, ap = rank_metrics(scores[evaluation].tolist(), y[evaluation].tolist())
    result = {"protocol": "heldout_component_ablation_v1", "variant": variant,
              "dataset": dataset, "seed": seed, "parameters": params,
              "n_labeled_anomalies": int(y[labeled].sum()),
              "F1": top_f1(scores[evaluation].tolist(), y[evaluation].tolist(), count),
              "AUC": float(np.clip(auc, 0, 1)),
              "AUPRC": float(np.clip(ap, 0, 1)),
              "runtime_seconds": time.perf_counter() - start}
    folder.mkdir(parents=True, exist_ok=True)
    labeled_set = set(labeled)
    write_csv(scores_path,
              ({"Original_Index": i, "Anomaly_Score": score,
                "True_Label": label,
                "Split": "train" if i in labeled_set else "unlabeled"}
               for i, (score, label) in enumerate(zip(scores, y))),
              ("Original_Index", "Anomaly_Score", "True_Label", "Split"))
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def summarize():
    expected = {(variant, dataset, seed) for variant in VARIANTS
                for dataset in DATASETS for seed in SEEDS}
    found = {}
    for variant, dataset, seed in expected:
        if variant == "full":
            row = run_one(variant, dataset, seed)
        else:
            path = OUT / variant / f"seed{seed}" / dataset / "metrics.json"
            if not path.exists():
                continue
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("protocol") != "heldout_component_ablation_v1":
                continue
        found[(variant, dataset, seed)] = row
    if set(found) != expected:
        print(f"Partial ablation results: {len(found)}/{len(expected)}", flush=True)
        return
    per_run = [found[(v, d, s)] for v in VARIANTS for d in DATASETS for s in SEEDS]
    write_csv(OUT / "per_run.csv", per_run,
              ("variant", "dataset", "seed", "n_labeled_anomalies", *METRICS,
               "runtime_seconds"))
    dataset_rows = []
    for variant in VARIANTS:
        for dataset in DATASETS:
            group = [found[(variant, dataset, seed)] for seed in SEEDS]
            dataset_rows.append({"variant": variant, "dataset": dataset,
                                 **{m: statistics.mean(row[m] for row in group)
                                    for m in METRICS}})
    write_csv(OUT / "dataset_summary.csv", dataset_rows,
              ("variant", "dataset", *METRICS))
    macro = []
    for variant in VARIANTS:
        group = [row for row in dataset_rows if row["variant"] == variant]
        macro.append({"variant": variant,
                      **{m: statistics.mean(row[m] for row in group) for m in METRICS}})
    write_csv(OUT / "macro_summary.csv", macro, ("variant", *METRICS))
    by_variant = {row["variant"]: row for row in macro}
    latex = [
        "\\begin{table}[!t]",
        "\\centering",
        "\\caption{Matched component comparisons on 20 prepared datasets (five splits each). Entries are macro means of held-out metrics.}",
        "\\label{tab:component_ablation}",
        "\\footnotesize",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Variant & F1@$B$ & AUC & AP \\\\",
        "\\midrule",
    ]
    for variant, label in TABLE_NAMES.items():
        row = by_variant[variant]
        latex.append(f"{label} & {row['F1']:.4f} & {row['AUC']:.4f} & {row['AUPRC']:.4f} \\\\")
    latex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "paper_component_ablation.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    dataset_lookup = {(row["variant"], row["dataset"]): row for row in dataset_rows}
    rng = np.random.default_rng(2026)
    resample_indices = rng.integers(0, len(DATASETS), size=(20000, len(DATASETS)))
    effects = []
    for variant in VARIANTS:
        if variant == "full":
            continue
        for metric in METRICS:
            paired = np.array([
                dataset_lookup[("full", dataset)][metric]
                - dataset_lookup[(variant, dataset)][metric]
                for dataset in DATASETS
            ])
            boot = paired[resample_indices].mean(axis=1)
            effects.append({"variant": variant, "metric": metric,
                            "full_minus_variant": float(paired.mean()),
                            "ci_low": float(np.quantile(boot, .025)),
                            "ci_high": float(np.quantile(boot, .975)),
                            "wins": int((paired > 1e-10).sum()),
                            "ties": int((np.abs(paired) <= 1e-10).sum()),
                            "losses": int((paired < -1e-10).sum())})
    for left, right in (("distance_heom", "distance_euclidean"),
                        ("full", "radius_half_sigma"),
                        ("full", "radius_sigma")):
        for metric in METRICS:
            paired = np.array([
                dataset_lookup[(left, dataset)][metric]
                - dataset_lookup[(right, dataset)][metric]
                for dataset in DATASETS
            ])
            boot = paired[resample_indices].mean(axis=1)
            effects.append({"variant": f"{left}_vs_{right}", "metric": metric,
                            "full_minus_variant": float(paired.mean()),
                            "ci_low": float(np.quantile(boot, .025)),
                            "ci_high": float(np.quantile(boot, .975)),
                            "wins": int((paired > 1e-10).sum()),
                            "ties": int((np.abs(paired) <= 1e-10).sum()),
                            "losses": int((paired < -1e-10).sum())})
    for left, right in (("distance_heom", "distance_euclidean"),
                        ("full", "radius_half_sigma"),
                        ("full", "radius_sigma")):
        for metric in METRICS:
            paired = np.array([
                dataset_lookup[(left, dataset)][metric]
                - dataset_lookup[(right, dataset)][metric]
                for dataset in DATASETS
            ])
            boot = paired[resample_indices].mean(axis=1)
            effects.append({"variant": f"{left}_vs_{right}", "metric": metric,
                            "full_minus_variant": float(paired.mean()),
                            "ci_low": float(np.quantile(boot, .025)),
                            "ci_high": float(np.quantile(boot, .975)),
                            "wins": int((paired > 1e-10).sum()),
                            "ties": int((np.abs(paired) <= 1e-10).sum()),
                            "losses": int((paired < -1e-10).sum())})
    write_csv(OUT / "paired_effects.csv", effects,
              ("variant", "metric", "full_minus_variant", "ci_low", "ci_high",
               "wins", "ties", "losses"))
    for row in macro:
        print(f"{row['variant']}: " + " ".join(f"{m}={row[m]:.4f}" for m in METRICS),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        default=[v for v in VARIANTS if v != "full"])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for variant in args.variants:
        for seed in args.seeds:
            for dataset in args.datasets:
                row = run_one(variant, dataset, seed, args.force)
                print(f"{variant} seed={seed} {dataset}: " +
                      " ".join(f"{m}={row[m]:.4f}" for m in METRICS), flush=True)
    summarize()


if __name__ == "__main__":
    main()
