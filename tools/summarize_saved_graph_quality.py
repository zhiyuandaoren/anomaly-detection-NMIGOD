"""Aggregate saved per-run graph diagnostics by dataset and matched seed."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_original_ratio"
METHODS = ("NE-GCN", "NE-GCN-focused", "GCN", "GCN-LOF")
SEEDS = (42, 7, 123, 2024, 31)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = []
    for method in METHODS:
        for seed in SEEDS:
            for folder in sorted((OUT / method / f"seed{seed}").iterdir()):
                path = folder / "graph_quality.json"
                if not path.exists():
                    continue
                record = json.loads(path.read_text(encoding="utf-8"))
                record.update(method=method, dataset=folder.name, seed=seed)
                if record.get("weighted_homophily_heldout") is not None:
                    record["weighted_cross_class_edge_share_heldout"] = (
                        1.0 - float(record["weighted_homophily_heldout"]))
                rows.append(record)

    grouped = {}
    for row in rows:
        grouped[(row["method"], row["dataset"], row["seed"])] = row
    if len(grouped) != len(rows):
        raise ValueError("Duplicate method/dataset/seed diagnostics")
    datasets = sorted({r["dataset"] for r in rows})
    expected = {(m, d, s) for m in METHODS for d in datasets for s in SEEDS}
    if set(grouped) != expected:
        missing = sorted(expected - set(grouped))
        raise ValueError(f"Incomplete graph diagnostics ({len(missing)} missing): {missing[:5]}")
    write_csv(OUT / "graph_quality_per_run.csv", rows)

    metrics = ("weighted_homophily_heldout",
               "weighted_cross_class_edge_share_heldout",
               "within_between_weight_ratio")
    dataset_means = {}
    for method in METHODS:
        for dataset in datasets:
            run_group = [grouped[(method, dataset, seed)] for seed in SEEDS]
            dataset_means[(method, dataset)] = {
                metric: float(np.mean([float(r[metric]) for r in run_group
                                       if r.get(metric) not in (None, "")]))
                for metric in metrics
                if any(r.get(metric) not in (None, "") for r in run_group)
            }

    rng = np.random.default_rng(2026)
    effects = []
    for candidate in ("NE-GCN", "NE-GCN-focused"):
        for metric in metrics:
            shared = [d for d in datasets
                      if metric in dataset_means[(candidate, d)]
                      and metric in dataset_means[("GCN", d)]]
            differences = np.array([dataset_means[(candidate, d)][metric] -
                                    dataset_means[("GCN", d)][metric]
                                    for d in shared])
            boot = differences[rng.integers(0, len(differences),
                                            size=(20000, len(differences)))].mean(axis=1)
            effects.append({
                "comparison": f"{candidate} minus GCN", "metric": metric,
                "datasets": len(shared), "mean_difference": float(differences.mean()),
                "bootstrap_95_low": float(np.quantile(boot, 0.025)),
                "bootstrap_95_high": float(np.quantile(boot, 0.975)),
                "wins": int((differences > 1e-12).sum()),
                "ties": int((np.abs(differences) <= 1e-12).sum()),
                "losses": int((differences < -1e-12).sum()),
            })
    write_csv(OUT / "graph_quality_comparisons.csv", effects)
    print(f"Aggregated {len(rows)} runs across {len(datasets)} datasets and {len(SEEDS)} seeds")
    for row in effects:
        if row["comparison"] == "NE-GCN minus GCN":
            print(row)


if __name__ == "__main__":
    main()
