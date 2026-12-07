"""Recompute paper-aligned baselines without evaluation-label score tuning.

Outputs are isolated from historical results. Semi-supervised runs use the
same 20/80 stratified splits as NMIGOD; unsupervised scores use all features
but never read labels to select a score direction, parameter, or threshold.
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch

from crossfit_eval import outer_split, set_split
from run_multiseed import DATASETS, FILE_MAP, GCN_KW, SEEDS


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "datasets"
UNSUP = {
    "ADFNR": ("ADFNR/detector.py", {"epsilon": 0.5}),
    "DASOD": ("DASOD/detector.py", {}),
    "GAE": ("GAE/detector.py", {"k_neighbors": 20, "epochs": 20,
                                    "lr": 0.01, "lambda_lasso": 0.001,
                                    "assumed_outlier_fraction": 0.10}),
    "NIEOD": ("NIEOD/detector.py", {"lambda_param": 0.5}),
}
SEMI = {
    "GCN-paper-architecture": ("GCN/detector.py", dict(GCN_KW)),
    "GCN-LOF-paper": ("GCN-LOF/detector.py",
                      dict(GCN_KW, lof_neighbors=10, alpha=0.5, beta=1.0)),
}
MODELS = {**UNSUP, **SEMI}
MIXED = {"breast-cancer", "diabetes", "hcv_v2", "horse", "ilpd", "parkinsons", "zoo"}
CATEGORICAL = {"car", "kr_vs_kp", "mushroom", "nursery"}


def parameters(name, dataset, seed):
    params = dict(MODELS[name][1])
    if name == "DASOD":
        # Paper Eq. (16) recommends K in [2,4] for categorical,
        # [5,8] for mixed, and [7,10] for numerical data.
        params.update(K=3 if dataset in CATEGORICAL else
                      6 if dataset in MIXED else 8, lambda_ratio=0.05)
    if name in SEMI:
        params["random_state"] = seed
    return params


def load_class(name):
    path, _ = MODELS[name]
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AnomalyDetectionFramework


def run_one(name, dataset, seed, output_root, force=False):
    is_semi = name in SEMI
    folder = output_root / name / ("seed" + str(seed) if is_semi else "one_run") / dataset
    folder.mkdir(parents=True, exist_ok=True)
    score_file = folder / "detection_results.csv"
    meta_file = folder / "run.json"
    if score_file.exists() and meta_file.exists() and not force:
        return "cached"

    source = DATA_ROOT / FILE_MAP.get(dataset, dataset + ".csv")
    frame = pd.read_csv(source)
    params = parameters(name, dataset, seed)
    model = load_class(name)(**params)
    model.df_raw = frame.copy()
    model.target_column = "class"
    model.anomaly_values = ["anomaly"]
    model.output_folder = str(folder)
    with contextlib.redirect_stdout(io.StringIO()):
        model.preprocess_data()
        labels = model.y_true.to_numpy(dtype=int)
        if is_semi:
            labeled, evaluation = outer_split(labels, seed)
            model._split_data = MethodType(
                lambda self: set_split(self, labeled, np.empty(0, dtype=int), evaluation),
                model)
            model.train_model()
            model.model.eval()
            with torch.no_grad():
                logits, _ = model.model(model.X_tensor, model.adj_norm)
                if name == "GCN-LOF-paper":
                    scores = torch.sigmoid(logits).cpu().numpy()
                else:
                    scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            split = np.full(len(labels), "unlabeled", dtype=object)
            split[labeled] = "train"
        else:
            model.train_model()
            model.get_anomaly_scores()
            scores = model.scores
            split = np.full(len(labels), "all", dtype=object)
    scores = np.asarray(scores, dtype=float)
    if len(scores) != len(labels) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores: {name} {dataset}")
    if name == "GAE" and (scores < 0).any():
        raise ValueError("GAE reconstruction error must be nonnegative")
    with score_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Original_Index", "Anomaly_Score", "True_Label", "Split"])
        writer.writerows(zip(range(len(scores)), scores, labels, split))
    meta_file.write_text(json.dumps({"method": name, "dataset": dataset,
                                     "seed": seed if is_semi else None,
                                     "parameters": params,
                                     "n": len(scores), "score_min": float(scores.min()),
                                     "score_max": float(scores.max())}, indent=2),
                         encoding="utf-8")
    return "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results_paper_baselines_matched")
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets",
                        help="Folder containing prepared CSV inputs")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    global DATA_ROOT
    DATA_ROOT = args.data_root
    for name in args.methods:
        for dataset in args.datasets:
            for seed in (args.seeds if name in SEMI else [None]):
                state = run_one(name, dataset, seed, args.output, args.force)
                print(name, dataset, seed, state, flush=True)


if __name__ == "__main__":
    main()
