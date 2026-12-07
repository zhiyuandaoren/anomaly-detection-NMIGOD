"""Plot F1 and AUC from a completed cross-fit experiment.

Partial results require --allow-partial and are visibly labeled as checks.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_multiseed import DATASETS, SEEDS


METHODS = ("GCN", "GCN-LOF", "NMIGOD")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results_crossfit_full/per_run.csv"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    if df.empty or set(df["protocol"]) != {"crossfit_v1"} or df["epochs"].nunique() != 1:
        parser.error("Input must contain one crossfit_v1 epoch setting")
    keys = ["method", "dataset", "seed"]
    if df.duplicated(keys).any():
        parser.error("Duplicate method/dataset/seed rows")
    expected = {(method, dataset, seed) for method in METHODS
                for dataset in DATASETS for seed in SEEDS}
    actual = set(df[keys].itertuples(index=False, name=None))
    complete = actual == expected
    if not complete and not args.allow_partial:
        parser.error(f"Incomplete experiment: {len(actual & expected)}/{len(expected)} expected runs; "
                     "use --allow-partial only for a diagnostic plot")
    if actual - expected:
        parser.error("Unexpected method, dataset or seed")

    datasets = [dataset for dataset in DATASETS if dataset in set(df["dataset"])]
    methods = [method for method in METHODS if method in set(df["method"])]
    width = 0.8 / len(methods)
    x = np.arange(len(datasets))
    fig, axes = plt.subplots(2, 1, figsize=(max(9, len(datasets) * 0.65), 8),
                             sharex=True, layout="constrained")
    for ax, metric in zip(axes, ("F1", "AUC")):
        for offset, method in enumerate(methods):
            grouped = df[df["method"] == method].groupby("dataset")[metric]
            means = grouped.mean().reindex(datasets)
            errors = grouped.sem().reindex(datasets).fillna(0)
            ax.bar(x + (offset - (len(methods) - 1) / 2) * width,
                   means, width, yerr=errors, capsize=2, label=method)
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(ncol=len(methods), loc="lower right")
    axes[1].set_xticks(x, datasets, rotation=55, ha="right")
    status = "complete 20-dataset, five-seed experiment" if complete else "partial diagnostic run"
    fig.suptitle(f"Cross-fit evaluation ({status}; {int(df['epochs'].iloc[0])} epochs)")
    output = args.output or args.input.parent / "comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
