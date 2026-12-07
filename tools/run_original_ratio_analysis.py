"""Evaluate graph detectors and post-hoc graph quality on untrimmed snapshots.

Graph construction and model fitting use features plus training labels only.
Evaluation labels are opened after fitting for metrics and descriptive graph
diagnostics; they never affect candidate edges, weights, or model selection.
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
import statistics
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from run_multiseed import DATASETS, FILE_MAP, GCN_KW, SEEDS


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "datasets_original_ratio"
OUT = ROOT / "results_original_ratio"
METHODS = ("NE-GCN", "NE-GCN-focused", "GCN", "GCN-LOF", "ExtraTrees",
           "HistGradientBoosting")
GRAPH_METHODS = ("NE-GCN", "GCN")
BASELINES = {
    "NE-GCN": ("NE_GCN/detector.py", dict(GCN_KW)),
    "GCN": ("GCN/detector.py", dict(GCN_KW)),
    "GCN-LOF": ("GCN-LOF/detector.py", dict(GCN_KW, lof_neighbors=10)),
}


def load_detector(method):
    rel, _ = BASELINES[method]
    spec = importlib.util.spec_from_file_location(
        "original_ratio_" + method.replace("-", "_"), ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AnomalyDetectionFramework


def dataset_path(dataset):
    return DATA_ROOT / FILE_MAP.get(dataset, dataset + ".csv")


def split_indices(y, seed):
    indices = np.arange(len(y))
    labeled, evaluation = train_test_split(
        indices, test_size=0.8, random_state=seed, stratify=y)
    return np.sort(labeled), np.sort(evaluation)


def set_split(model, labeled, evaluation):
    n = len(model.y_true)
    model.train_mask = np.zeros(n, dtype=bool)
    model.val_mask = np.zeros(n, dtype=bool)
    model.test_mask = np.zeros(n, dtype=bool)
    model.unlabeled_mask = np.zeros(n, dtype=bool)
    model.train_mask[labeled] = True
    model.unlabeled_mask[evaluation] = True
    model.eval_mask = model.unlabeled_mask
    model.labeled_mask = model.train_mask.copy()


def rank_metrics(y, score, budget):
    pred = np.zeros(len(y), dtype=int)
    pred[np.argsort(-score, kind="stable")[:budget]] = 1
    return {
        "F1_at_B": float(f1_score(y, pred, zero_division=0)),
        "AUC": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
        "AP": float(average_precision_score(y, score)) if y.sum() else None,
        "budget": int(budget),
        "evaluation_anomaly_ratio": float(np.mean(y)),
    }


def extract_scores(model, method):
    model.model.eval()
    with torch.no_grad():
        if method in {"NE-GCN", "NE-GCN-focused"}:
            logits, embedding = model.model(model.X_gcn_tensor, model.norm_adj)
        elif method == "GCN":
            logits, embedding = model.model(model.X_tensor, model.adj_norm)
        else:
            logits, embedding = model.model(model.X_tensor, model.adj_norm)
    if method == "GCN-LOF":
        scores = torch.sigmoid(logits).cpu().numpy()
    else:
        scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    # Keep graph diagnostics in NumPy regardless of the detector head.  The
    # LOF head returns a scalar logit but its encoder still returns a tensor;
    # passing that tensor to NumPy arithmetic triggers Torch dispatch and
    # breaks reductions such as np.sum(axis=...).
    if hasattr(embedding, "detach"):
        embedding = embedding.detach().cpu().numpy()
    return scores.astype(float), embedding


def graph_quality(model, method, y, evaluation, embedding):
    if method in {"NE-GCN", "NE-GCN-focused"}:
        ii, jj = model.knn_pairs
        weights = np.asarray(model._w_knn, dtype=float)
        keep = weights > 0
        ii, jj, weights = ii[keep], jj[keep], weights[keep]
        # The detector restores one strongest candidate for each isolated node.
        degree = np.zeros(len(y), dtype=np.int64)
        np.add.at(degree, ii, 1)
        np.add.at(degree, jj, 1)
        isolated = np.flatnonzero(degree == 0)
        if len(isolated):
            all_i, all_j = model.knn_pairs
            all_w = np.asarray(model._w_knn, dtype=float)
            extras_i, extras_j, extras_w = [], [], []
            for node in isolated:
                candidates = np.flatnonzero(all_i == node)
                if len(candidates):
                    best = candidates[np.argmax(all_w[candidates])]
                    extras_i.append(all_i[best])
                    extras_j.append(all_j[best])
                    extras_w.append(max(all_w[best], 1e-3))
            if extras_i:
                ii = np.concatenate([ii, extras_i])
                jj = np.concatenate([jj, extras_j])
                weights = np.concatenate([weights, extras_w])
        candidate_count = len(model.knn_pairs[0])
    else:
        x = (model.X_features if method == "GCN" else
             model.X_tensor.detach().cpu().numpy())
        k = min(10, len(y) - 1)
        neighbors = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(x)
        indices = neighbors.kneighbors(return_distance=False)
        ii = np.repeat(np.arange(len(y)), k)
        jj = np.concatenate([row[row != i][:k] for i, row in enumerate(indices)])
        weights = np.ones(len(ii), dtype=float)
        candidate_count = len(ii)

    # Symmetrize candidate arcs as an undirected edge set, without self loops.
    left = np.minimum(ii, jj)
    right = np.maximum(ii, jj)
    pair_weight = {}
    for a, b, w in zip(left, right, weights):
        if a == b:
            continue
        key = (int(a), int(b))
        pair_weight[key] = max(pair_weight.get(key, 0.0), float(w))
    edges = list(pair_weight)
    edge_weights = np.array([pair_weight[e] for e in edges], dtype=float)
    if not edges:
        return {"candidate_directed_edges": candidate_count,
                "undirected_edges": 0}
    a = np.fromiter((e[0] for e in edges), dtype=np.int64)
    b = np.fromiter((e[1] for e in edges), dtype=np.int64)
    same = y[a] == y[b]
    heldout_edge = np.isin(a, evaluation) & np.isin(b, evaluation)
    emb_delta = np.square(embedding[a] - embedding[b]).sum(axis=1)
    if method in {"NE-GCN", "NE-GCN-focused"}:
        x = model.X_gcn_np
    elif method == "GCN":
        x = model.X_features
    else:
        x = model.X_tensor.detach().cpu().numpy()
    input_delta = np.square(x[a] - x[b]).sum(axis=1)
    result = {
        "candidate_directed_edges": int(candidate_count),
        "undirected_edges": len(edges),
        "weighted_homophily_all": float(np.average(same, weights=edge_weights)),
        "unweighted_homophily_all": float(np.mean(same)),
        "heldout_edge_count": int(heldout_edge.sum()),
        "weighted_homophily_heldout": (float(np.average(
            same[heldout_edge], weights=edge_weights[heldout_edge]))
            if heldout_edge.any() else None),
        "weighted_cross_class_edge_share_heldout": (float(
            edge_weights[heldout_edge & ~same].sum() /
            max(edge_weights[heldout_edge].sum(), 1e-12))
            if heldout_edge.any() else None),
        "heldout_edge_count_anomaly_normal": int(
            (heldout_edge & ~same).sum()),
        "within_between_weight_ratio": float(
            edge_weights[same].mean() / max(edge_weights[~same].mean(), 1e-12))
            if (~same).any() and same.any() else None,
        "input_edge_variance_per_feature": float(np.average(
            input_delta / max(x.shape[1], 1), weights=edge_weights)),
        "embedding_edge_variance_per_feature": float(np.average(
            emb_delta / max(embedding.shape[1], 1), weights=edge_weights)),
        "message_smoothing_ratio": float(
            (np.average(emb_delta / max(embedding.shape[1], 1), weights=edge_weights)) /
            max(np.average(input_delta / max(x.shape[1], 1), weights=edge_weights), 1e-12)),
        "evaluation_embedding_fisher_ratio": (float(
            np.sum(np.square(embedding[evaluation][y[evaluation] == 1].mean(axis=0) -
                             embedding[evaluation][y[evaluation] == 0].mean(axis=0))) /
            max(np.mean(np.var(embedding[evaluation][y[evaluation] == 1], axis=0)) +
                np.mean(np.var(embedding[evaluation][y[evaluation] == 0], axis=0)), 1e-12))
            if len(np.unique(y[evaluation])) == 2 else None),
    }
    return result


def run_graph(method, dataset, seed, epochs, force=False):
    folder = OUT / method / f"seed{seed}" / dataset
    metrics_path = folder / "metrics.json"
    graph_path = folder / "graph_quality.json"
    score_path = folder / "detection_results.csv"
    if metrics_path.exists() and graph_path.exists() and score_path.exists() and not force:
        saved = json.loads(metrics_path.read_text(encoding="utf-8"))
        expected_protocol = ("original_ratio_focused_v1" if method == "NE-GCN-focused"
                             else "original_ratio_v1")
        if (saved.get("protocol") == expected_protocol
                and saved.get("method") == method
                and saved.get("dataset") == dataset
                and saved.get("seed") == seed
                and saved.get("epochs") == epochs):
            return saved
    data = pd.read_csv(dataset_path(dataset))
    detector_method = "NE-GCN" if method == "NE-GCN-focused" else method
    params = dict(BASELINES[detector_method][1])
    if method == "NE-GCN-focused":
        params.update(radius_mode="half_sigma", use_ne_augment=False,
                      ne_node_feature=False, ne_candidate_distance=False,
                      preserve_nonpositive_edges=True)
    params["epochs"] = epochs
    model = load_detector(detector_method)(random_state=seed, **params)
    model.df_raw = data.copy()
    model.target_column = "class"
    model.anomaly_values = ["anomaly"]
    with contextlib.redirect_stdout(io.StringIO()):
        model.preprocess_data()
    y = model.y_true.to_numpy(dtype=int)
    labeled, evaluation = split_indices(y, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        model._split_data = MethodType(
            lambda self: set_split(self, labeled, evaluation), model)
        model.train_model()
    scores, embedding = extract_scores(model, method)
    # Test labels are touched only after the model and graph are fixed.
    n_labeled_anomalies = int(y[labeled].sum())
    budget = max(1, math.ceil(n_labeled_anomalies * len(evaluation) / len(labeled)))
    result = {
        "protocol": ("original_ratio_focused_v1" if method == "NE-GCN-focused"
                     else "original_ratio_v1"), "method": method,
        "dataset": dataset, "seed": seed, "epochs": epochs,
        "n_objects": len(y), "n_anomalies": int(y.sum()),
        "anomaly_ratio": float(y.mean()), "n_labeled": len(labeled),
        "n_labeled_anomalies": n_labeled_anomalies,
        "n_evaluation": len(evaluation),
        "score_file": str(score_path),
        **rank_metrics(y[evaluation], scores[evaluation], budget),
    }
    graph = graph_quality(model, method, y, evaluation, embedding)
    folder.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    graph_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    split = np.full(len(y), "unlabeled", dtype=object)
    split[labeled] = "train"
    pd.DataFrame({"Original_Index": np.arange(len(y)), "Anomaly_Score": scores,
                  "True_Label": y, "Split": split}).to_csv(score_path, index=False)
    return result


def run_extratrees(dataset, seed):
    folder = OUT / "ExtraTrees" / f"seed{seed}" / dataset
    metrics_path = folder / "metrics.json"
    score_path = folder / "detection_results.csv"
    if metrics_path.exists() and score_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    data = pd.read_csv(dataset_path(dataset))
    y = data.pop("class").eq("anomaly").to_numpy(dtype=int)
    labeled, evaluation = split_indices(y, seed)
    numeric = data.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in data.columns if c not in numeric]
    transformer = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(handle_unknown="ignore")), categorical),
    ], remainder="drop")
    x = transformer.fit_transform(data)
    clf = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=1,
                               class_weight="balanced", random_state=seed,
                               n_jobs=-1)
    clf.fit(x[labeled], y[labeled])
    score = clf.predict_proba(x[evaluation])[:, 1]
    budget = max(1, math.ceil(int(y[labeled].sum()) * len(evaluation) / len(labeled)))
    result = {"protocol": "original_ratio_v1", "method": "ExtraTrees",
              "dataset": dataset, "seed": seed, "n_objects": len(y),
              "n_anomalies": int(y.sum()), "anomaly_ratio": float(y.mean()),
              "n_labeled": len(labeled), "n_labeled_anomalies": int(y[labeled].sum()),
              "n_evaluation": len(evaluation),
              "score_file": str(score_path),
              **rank_metrics(y[evaluation], score, budget)}
    folder.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    full_score = clf.predict_proba(x)[:, 1]
    split = np.full(len(y), "unlabeled", dtype=object)
    split[labeled] = "train"
    pd.DataFrame({"Original_Index": np.arange(len(y)), "Anomaly_Score": full_score,
                  "True_Label": y, "Split": split}).to_csv(score_path, index=False)
    return result


def run_hist_gradient_boosting(dataset, seed):
    folder = OUT / "HistGradientBoosting" / f"seed{seed}" / dataset
    metrics_path = folder / "metrics.json"
    score_path = folder / "detection_results.csv"
    if metrics_path.exists() and score_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    data = pd.read_csv(dataset_path(dataset))
    y = data.pop("class").eq("anomaly").to_numpy(dtype=int)
    labeled, evaluation = split_indices(y, seed)
    numeric = data.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in data.columns if c not in numeric]
    transformer = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         categorical),
    ], remainder="drop", sparse_threshold=0)
    x = transformer.fit_transform(data)
    n_pos = int(y[labeled].sum())
    n_neg = len(labeled) - n_pos
    weights = np.where(y[labeled] == 1, len(labeled) / (2 * n_pos),
                       len(labeled) / (2 * n_neg))
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                         l2_regularization=1.0,
                                         random_state=seed)
    clf.fit(x[labeled], y[labeled], sample_weight=weights)
    score = clf.predict_proba(x[evaluation])[:, 1]
    budget = max(1, math.ceil(n_pos * len(evaluation) / len(labeled)))
    result = {"protocol": "original_ratio_v1", "method": "HistGradientBoosting",
              "dataset": dataset, "seed": seed, "n_objects": len(y),
              "n_anomalies": int(y.sum()), "anomaly_ratio": float(y.mean()),
              "n_labeled": len(labeled), "n_labeled_anomalies": n_pos,
              "n_evaluation": len(evaluation),
              "score_file": str(score_path),
              **rank_metrics(y[evaluation], score, budget)}
    folder.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    full_score = clf.predict_proba(x)[:, 1]
    split = np.full(len(y), "unlabeled", dtype=object)
    split[labeled] = "train"
    pd.DataFrame({"Original_Index": np.arange(len(y)), "Anomaly_Score": full_score,
                  "True_Label": y, "Split": split}).to_csv(score_path, index=False)
    return result


def summarize(epochs, seeds):
    per_run, graph_rows = [], []
    for method in METHODS:
        for seed in seeds:
            for dataset in DATASETS:
                path = OUT / method / f"seed{seed}" / dataset / "metrics.json"
                if not path.exists():
                    continue
                per_run.append(json.loads(path.read_text(encoding="utf-8")))
                gp = path.with_name("graph_quality.json")
                if gp.exists():
                    graph_rows.append({"method": method, **json.loads(
                        gp.read_text(encoding="utf-8")), "dataset": dataset, "seed": seed})
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in per_run for k in r))
    with (OUT / "per_run.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(per_run)
    if graph_rows:
        fields = list(dict.fromkeys(k for r in graph_rows for k in r))
        with (OUT / "graph_quality_per_run.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(graph_rows)
        graph_metrics = ("weighted_homophily_heldout",
                         "weighted_cross_class_edge_share_heldout",
                         "within_between_weight_ratio",
                         "message_smoothing_ratio", "evaluation_embedding_fisher_ratio")
        graph_means = {}
        for method in GRAPH_METHODS + ("NE-GCN-focused",):
            for dataset in DATASETS:
                records = [r for r in graph_rows
                           if r["method"] == method and r["dataset"] == dataset]
                if records:
                    graph_means[(method, dataset)] = {
                        metric: statistics.mean(r[metric] for r in records
                                               if r.get(metric) is not None)
                        for metric in graph_metrics
                        if any(r.get(metric) is not None for r in records)
                    }
        rng = np.random.default_rng(2026)
        graph_effects = []
        for candidate in ("NE-GCN", "NE-GCN-focused"):
            for metric in graph_metrics:
                shared = [d for d in DATASETS if (candidate, d) in graph_means
                          and ("GCN", d) in graph_means
                          and metric in graph_means[(candidate, d)]
                          and metric in graph_means[("GCN", d)]]
                if not shared:
                    continue
                diff = np.array([graph_means[(candidate, d)][metric] -
                                 graph_means[("GCN", d)][metric] for d in shared])
                samples = rng.integers(0, len(diff), size=(20000, len(diff)))
                low, high = np.quantile(diff[samples].mean(axis=1), [0.025, 0.975])
                graph_effects.append({"comparison": f"{candidate} minus GCN",
                                      "metric": metric, "datasets": len(shared),
                                      "mean_difference": float(diff.mean()),
                                      "bootstrap_95_low": float(low),
                                      "bootstrap_95_high": float(high),
                                      "wins": int((diff > 1e-12).sum()),
                                      "ties": int((np.abs(diff) <= 1e-12).sum()),
                                      "losses": int((diff < -1e-12).sum())})
        with (OUT / "graph_quality_comparisons.csv").open(
                "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(graph_effects[0]))
            w.writeheader(); w.writerows(graph_effects)
    dataset_summary = []
    for method in METHODS:
        for dataset in DATASETS:
            group = [r for r in per_run if r["method"] == method and r["dataset"] == dataset]
            if not group:
                continue
            row = {"method": method, "dataset": dataset, "seeds": len(group)}
            for metric in ("F1_at_B", "AUC", "AP"):
                vals = [r[metric] for r in group]
                row[metric] = statistics.mean(vals)
                row[metric + "_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
            dataset_summary.append(row)
    with (OUT / "dataset_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=("method", "dataset", "seeds", "F1_at_B",
                                          "F1_at_B_std", "AUC", "AUC_std", "AP", "AP_std"))
        w.writeheader(); w.writerows(dataset_summary)
    macro = []
    for method in METHODS:
        group = [r for r in dataset_summary if r["method"] == method]
        if group:
            macro.append({"method": method, "datasets": len(group),
                          **{m: statistics.mean(r[m] for r in group)
                             for m in ("F1_at_B", "AUC", "AP")}})
    with (OUT / "macro_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=("method", "datasets", "F1_at_B", "AUC", "AP"))
        w.writeheader(); w.writerows(macro)
    # Pair at the dataset level after averaging matched seeds.  Using raw run
    # rows here would silently overwrite four of the five seeds per dataset.
    indexed = {(r["dataset"], r["method"]): r for r in dataset_summary}
    paired_rows = []
    rng = np.random.default_rng(2026)
    datasets = [d for d in DATASETS if (d, "NE-GCN") in indexed and (d, "GCN") in indexed]
    comparisons = [(candidate, comparator)
                   for candidate in ("NE-GCN", "NE-GCN-focused")
                   for comparator in ("GCN", "GCN-LOF", "ExtraTrees",
                                      "HistGradientBoosting")]
    comparisons.append(("NE-GCN", "NE-GCN-focused"))
    for candidate, comparator in comparisons:
        shared = [d for d in DATASETS if (d, candidate) in indexed
                  and (d, comparator) in indexed]
        for metric in ("F1_at_B", "AUC", "AP"):
            diffs = np.array([indexed[(d, candidate)][metric] -
                              indexed[(d, comparator)][metric] for d in shared])
            samples = rng.integers(0, len(diffs), size=(20000, len(diffs)))
            low, high = np.quantile(diffs[samples].mean(axis=1), [0.025, 0.975])
            wins = int((diffs > 1e-12).sum())
            losses = int((diffs < -1e-12).sum())
            ties = int((np.abs(diffs) <= 1e-12).sum())
            n_non_tied = wins + losses
            p_sign = (float(binomtest(wins, n_non_tied, p=0.5,
                                      alternative="two-sided").pvalue)
                      if n_non_tied else 1.0)
            paired_rows.append({"comparison": f"{candidate} minus {comparator}",
                                "metric": metric, "datasets": len(shared),
                                "mean_difference": float(diffs.mean()),
                                "bootstrap_95_low": float(low),
                                "bootstrap_95_high": float(high),
                                "wins": wins, "ties": ties, "losses": losses,
                                "sign_test_p_unadjusted": p_sign})
    with (OUT / "paired_comparisons.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0]))
        w.writeheader(); w.writerows(paired_rows)

    # Group results by the parsed categorical-field share in the saved inputs.
    group_rows = []
    for dataset in DATASETS:
        frame = pd.read_csv(dataset_path(dataset))
        x = frame.drop(columns=["class"])
        cat_share = sum(not pd.api.types.is_numeric_dtype(x[c]) for c in x.columns) / max(1, len(x.columns))
        group = "categorical_rich" if cat_share >= 0.5 else (
            "mixed_with_categorical" if cat_share > 0 else "parsed_numeric_only")
        for method in METHODS:
            rows = [r for r in per_run if r["dataset"] == dataset and r["method"] == method]
            if rows:
                group_rows.append({"dataset": dataset, "method": method,
                                   "parsed_categorical_share": cat_share,
                                   "group": group,
                                   **{metric: statistics.mean(r[metric] for r in rows)
                                      for metric in ("F1_at_B", "AUC", "AP")}})
    with (OUT / "dataset_type_analysis.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0]))
        w.writeheader(); w.writerows(group_rows)
    grouped = []
    for group in dict.fromkeys(r["group"] for r in group_rows):
        for method in METHODS:
            rows = [r for r in group_rows if r["group"] == group and r["method"] == method]
            if rows:
                grouped.append({"group": group, "method": method, "datasets": len(rows),
                                **{metric: statistics.mean(r[metric] for r in rows)
                                   for metric in ("F1_at_B", "AUC", "AP")}})
    with (OUT / "group_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(grouped[0]))
        w.writeheader(); w.writerows(grouped)
    print(json.dumps(macro, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for method in args.methods:
        for seed in args.seeds:
            for dataset in args.datasets:
                if method == "ExtraTrees":
                    row = run_extratrees(dataset, seed)
                elif method == "HistGradientBoosting":
                    row = run_hist_gradient_boosting(dataset, seed)
                else:
                    row = run_graph(method, dataset, seed, args.epochs, args.force)
                print(f"{method} seed={seed} {dataset}: F1@B={row['F1_at_B']:.4f} "
                      f"AUC={row['AUC']:.4f} AP={row['AP']:.4f}", flush=True)
    summarize(args.epochs, args.seeds)


if __name__ == "__main__":
    main()
