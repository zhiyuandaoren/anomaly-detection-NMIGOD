"""Matched rare10 experiments with training-label-only NE-GCN selection.

No tree estimators are imported or run. Graph variants reuse the two-layer
128-unit GCN, optimizer, epochs, dropout, and masked unweighted CE. Candidate
selection uses two-fold out-of-fold predictions within the 20% labeled set.
Held-out labels are read only after candidate selection and final refitting.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import shutil
import time
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from run_multiseed import DATASETS, FILE_MAP, GCN_KW, SEEDS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets_rare10"
OUT = ROOT / "results_rare10"
PROTOCOL = "rare10_nested_v1"
LARGE = ["nsl_kdd", "creditcard", "skin", "covertype", "kddcup99"]


def load_module(method):
    path = ROOT / {"NE-GCN": "NE_GCN/detector.py",
                   "GCN": "GCN/detector.py", "GCN-LOF": "GCN-LOF/detector.py"}[method]
    spec = importlib.util.spec_from_file_location("rare10_" + method.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NE_GCN = load_module("NE-GCN")
VARIANTS = list(NE_GCN.MODES)
sparse_blend = NE_GCN.retain_self


def source(dataset, large=False):
    return DATA / ("large" if large else "") / FILE_MAP.get(dataset, dataset + ".csv")


def masks(model, labeled, evaluation):
    n = len(model.y_true)
    for attr in ("train_mask", "val_mask", "test_mask", "unlabeled_mask"):
        setattr(model, attr, np.zeros(n, dtype=bool))
    model.train_mask[labeled] = True
    model.unlabeled_mask[evaluation] = True
    model.labeled_mask = model.train_mask.copy()
    model.eval_mask = model.unlabeled_mask


def split(y, seed):
    labeled, evaluation = train_test_split(np.arange(len(y)), test_size=0.8,
                                          random_state=seed, stratify=y)
    return np.sort(labeled), np.sort(evaluation)


def metrics(y, scores, budget):
    pred = np.zeros(len(y), dtype=int)
    pred[np.argsort(-scores, kind="stable")[:budget]] = 1
    return {"F1_at_B": float(f1_score(y, pred, zero_division=0)),
            "AUC": float(roc_auc_score(y, scores)),
            "AP": float(average_precision_score(y, scores)), "budget": int(budget)}


def save_run(method, dataset, seed, y, scores, labeled, evaluation,
             elapsed, extra=None, large=False):
    folder = OUT / ("large" if large else "main") / method / f"seed{seed}" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    assert len(np.intersect1d(labeled, evaluation)) == 0
    assert len(labeled) + len(evaluation) == len(y)
    assert len(scores) == len(y) and np.isfinite(scores).all()
    budget = max(1, math.ceil(int(y[labeled].sum()) * len(evaluation) / len(labeled)))
    row = {"protocol": PROTOCOL, "method": method, "dataset": dataset,
           "seed": seed, "n_objects": len(y), "n_anomalies": int(y.sum()),
           "anomaly_ratio": float(y.mean()), "n_labeled": len(labeled),
           "n_labeled_anomalies": int(y[labeled].sum()), "n_evaluation": len(evaluation),
           "data_sha256": hashlib.sha256(source(dataset, large).read_bytes()).hexdigest(),
           "parameters": GCN_KW, "elapsed_seconds": elapsed,
           **metrics(y[evaluation], scores[evaluation], budget), **(extra or {})}
    assignment = np.full(len(y), "unlabeled", dtype=object)
    assignment[labeled] = "train"
    pd.DataFrame({"Original_Index": np.arange(len(y)), "Anomaly_Score": scores,
                  "True_Label": y, "Split": assignment}).to_csv(folder / "scores.csv", index=False)
    (folder / "metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(f"{method} {dataset} seed{seed}: F1={row['F1_at_B']:.4f} AUC={row['AUC']:.4f} "
          f"AP={row['AP']:.4f} {row.get('selected_variant', '')}", flush=True)
    return row


def cached(method, dataset, seed, large=False):
    path = OUT / ("large" if large else "main") / method / f"seed{seed}" / dataset / "metrics.json"
    if path.exists():
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("protocol") == PROTOCOL and row.get("data_sha256") == hashlib.sha256(source(dataset, large).read_bytes()).hexdigest():
            return row
    return None


def fit_baseline(method, dataset, seed, large=False):
    if cached(method, dataset, seed, large):
        return
    data = pd.read_csv(source(dataset, large), low_memory=False)
    label = "label" if large else "class"
    y = (data[label].astype(str) == ("1" if large else "anomaly")).to_numpy(dtype=int)
    labeled, evaluation = split(y, seed)
    # Identical unchanged large samples can reuse their verified current-method
    # scores; changed samples are always fit again.
    if large and dataset in ("creditcard", "covertype"):
        old_input = ROOT / "results_large_semi_current/prepared" / (dataset + "_n50000.csv")
        old_method = "NMIGOD" if method == "NE-GCN-original" else method
        old_folder = ROOT / "results_large_semi_current" / old_method / f"seed{seed}" / dataset
        old_scores_path = old_folder / "scores.csv"
        old_metrics_path = old_folder / "metrics.json"
        if (old_input.is_file() and old_scores_path.is_file() and old_metrics_path.is_file()
                and data.equals(pd.read_csv(old_input, low_memory=False))):
            old_scores = pd.read_csv(old_scores_path)
            old_meta = json.loads(old_metrics_path.read_text(encoding="utf-8"))
            assert old_meta["parameters"] == dict(GCN_KW, **({"lof_neighbors": 10, "alpha": .5, "beta": 1.0} if method == "GCN-LOF" else {}))
            assert np.array_equal(y, old_scores.True_Label.to_numpy())
            assert np.array_equal(labeled, np.flatnonzero(old_scores.Split.eq("train")))
            save_run(method, dataset, seed, y, old_scores.Anomaly_Score.to_numpy(), labeled,
                     evaluation, old_meta["elapsed_seconds"], {"verified_reuse": str(old_folder)}, large)
            return
    detector_method = "NE-GCN" if method == "NE-GCN-original" else method
    params = dict(GCN_KW)
    if method == "GCN-LOF":
        params.update(lof_neighbors=10, alpha=.5, beta=1.0)
    with contextlib.redirect_stdout(io.StringIO()):
        model = load_module(detector_method).AnomalyDetectionFramework(random_state=seed, **params)
        model.df_raw, model.target_column = data, label
        model.anomaly_values = ["1" if large else "anomaly"]
        model.preprocess_data()
        assert np.array_equal(y, model.y_true.to_numpy(dtype=int))
        model._split_data = MethodType(lambda self: masks(self, labeled, evaluation), model)
        start = time.perf_counter()
        model.train_model()
    model.model.eval()
    with torch.no_grad():
        if detector_method == "NE-GCN":
            logits, _ = model.model(model.X_gcn_tensor, model.norm_adj)
        else:
            logits, _ = model.model(model.X_tensor, model.adj_norm)
        score = (torch.sigmoid(logits) if method == "GCN-LOF" else
                 torch.softmax(logits, dim=1)[:, 1]).cpu().numpy().reshape(-1)
    save_run(method, dataset, seed, y, score, labeled, evaluation, time.perf_counter() - start, large=large)


def prepare_graphs(dataset, large=False, include_multiscale=True):
    cache = OUT / "graph_cache" / ("large" if large else "main") / (dataset + ".pt")
    fingerprint = hashlib.sha256(source(dataset, large).read_bytes()).hexdigest()
    if cache.exists():
        content = torch.load(cache, weights_only=False)
        if content["sha256"] == fingerprint and (not include_multiscale or "multiscale" in content["graphs"]):
            return content
    module = load_module("NE-GCN")
    with contextlib.redirect_stdout(io.StringIO()):
        model = module.AnomalyDetectionFramework(random_state=42, **GCN_KW)
        model.df_raw = pd.read_csv(source(dataset, large), low_memory=False)
        model.target_column = "label" if large else "class"
        model.anomaly_values = ["1" if large else "anomaly"]
        model.preprocess_data()
        model._compute_attribute_statistics()
        counts, entropy = model._compute_neighborhood_entropy()
        ne_norm = (entropy - entropy.min()) / max(float(np.ptp(entropy)), 1e-12)
        x = np.hstack([model.X_gcn_np, ne_norm[:, None]]).astype(np.float32)
        ii, jj = model._find_knn_pairs(x)
        model._compute_nmi_weights(ii, jj, counts, entropy)
        model._build_knn_adj(ii, jj, model._w_knn)
        modes = VARIANTS if include_multiscale else VARIANTS[:5]
        graphs = model.propagation_graphs(ii, jj, entropy, modes, device="cpu")
    content = {"sha256": fingerprint, "x": torch.from_numpy(x),
               "y": model.y_true.to_numpy(dtype=int), "graphs": graphs,
               "multiscale_radius_multipliers": [.5, 1.0, 2.0],
               "shared_candidate_directed_edges": int(len(ii))}
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(content, cache)
    return content


def fit_scores(content, variant, train, seed):
    # Identical initialization and dropout random stream for every candidate.
    torch.manual_seed(seed)
    np.random.seed(seed)
    classifier = load_module("NE-GCN").GCNClassifier(
        content["x"].shape[1], hidden1=128, hidden2=128, dropout=.5)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=.01, weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss()
    targets = torch.as_tensor(content["y"][train], dtype=torch.long)
    x, graph = content["x"], content["graphs"][variant]
    classifier.train()
    for _ in range(200):
        optimizer.zero_grad()
        logits, _ = classifier(x, graph)
        loss = criterion(logits[train], targets)
        loss.backward()
        optimizer.step()
    classifier.eval()
    with torch.no_grad():
        logits, _ = classifier(x, graph)
    return torch.softmax(logits, dim=1)[:, 1].numpy().astype(float)


def run_optimization(dataset, seed):
    if cached("NE-GCN", dataset, seed) and cached("NE-GCN-original", dataset, seed):
        return
    start = time.perf_counter()
    content = prepare_graphs(dataset)
    y = content["y"]
    labeled, evaluation = split(y, seed)
    counts = np.bincount(y[labeled], minlength=2)
    if counts.min() < 2:
        raise ValueError(f"Two-fold inner validation requires two labeled positives: {dataset} seed{seed}")
    folds = list(StratifiedKFold(n_splits=2, shuffle=True,
                                random_state=seed + 10000).split(labeled, y[labeled]))
    audit = {"protocol": PROTOCOL, "dataset": dataset, "seed": seed,
             "data_sha256": content["sha256"], "selection_metric": "labeled_twofold_OOF_AP",
             "outer_labeled_indices": labeled.tolist(),
             "outer_evaluation_indices": evaluation.tolist(), "candidates": {}}
    inner_folder = OUT / "selection" / f"seed{seed}" / dataset
    inner_folder.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        p = inner_folder / (variant + ".json")
        if p.exists():
            record = json.loads(p.read_text(encoding="utf-8"))
            if record.get("data_sha256") != content["sha256"]:
                raise ValueError("Stale inner run")
        else:
            oof = np.full(len(y), np.nan)
            fold_audit = []
            for fold, (tr_rel, va_rel) in enumerate(folds):
                tr, va = labeled[tr_rel], labeled[va_rel]
                assert not np.intersect1d(tr, evaluation).size
                assert not np.intersect1d(va, evaluation).size
                score = fit_scores(content, variant, tr, seed + 1000 * (fold + 1))
                oof[va] = score[va]
                fold_audit.append({"train": tr.tolist(), "validation": va.tolist()})
            assert np.isfinite(oof[labeled]).all()
            # AP is computed separately per fold, avoiding scale differences
            # between independent classifiers trained on the two halves.
            ap = np.mean([average_precision_score(y[labeled[va]], oof[labeled[va]])
                          for _, va in folds])
            record = {"variant": variant, "data_sha256": content["sha256"],
                      "validation_AP": float(ap), "folds": fold_audit}
            p.write_text(json.dumps(record, indent=2), encoding="utf-8")
        audit["candidates"][variant] = record
    # Prespecified conservative tie rule favors the original operator.
    selected = max(VARIANTS, key=lambda v: (audit["candidates"][v]["validation_AP"], -VARIANTS.index(v)))
    audit["selected_variant"] = selected
    (inner_folder / "selection.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    for variant, method in (("original", "NE-GCN-original"), (selected, "NE-GCN")):
        if cached(method, dataset, seed):
            continue
        scores = fit_scores(content, variant, labeled, seed)
        save_run(method, dataset, seed, y, scores, labeled, evaluation,
                 time.perf_counter() - start,
                 {"selected_variant": variant, "selection_file": str(inner_folder / "selection.json"),
                  "selection_candidates": VARIANTS, "inner_validation_folds": 2})


def run_large_variant(dataset, seed, variant):
    transfer_path = OUT / "large_transfer_selection.json"
    transfer = json.loads(transfer_path.read_text(encoding="utf-8"))
    assert transfer["selected_variant"] == variant
    assert transfer["outer_runs"] == len(DATASETS) * len(SEEDS)
    if cached("NE-GCN", dataset, seed, True):
        assert cached("NE-GCN", dataset, seed, True)["selected_variant"] == variant
        return
    start = time.perf_counter()
    content = prepare_graphs(dataset, True, "multiscale" in variant)
    y = content["y"]
    labeled, evaluation = split(y, seed)
    scores = fit_scores(content, variant, labeled, seed)
    save_run("NE-GCN", dataset, seed, y, scores, labeled, evaluation,
             time.perf_counter() - start,
             {"selected_variant": variant, "large_variant_fixed_from_main_validation": True}, True)


def summarize():
    for group in ("main", "large"):
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in (OUT / group).glob("*/seed*/*/metrics.json")]
        if not rows:
            continue
        fields = ["method", "dataset", "seed", "n_objects", "n_anomalies", "anomaly_ratio",
                  "n_labeled", "n_labeled_anomalies", "n_evaluation", "F1_at_B", "AUC", "AP", "budget", "elapsed_seconds", "selected_variant"]
        write_csv(OUT / group / "per_run.csv", rows, fields)
        ds_rows = []
        for method, ds in sorted({(r["method"], r["dataset"]) for r in rows}):
            records = [r for r in rows if r["method"] == method and r["dataset"] == ds]
            ds_rows.append({"method": method, "dataset": ds, "seeds": len(records),
                            **{m: float(np.mean([r[m] for r in records])) for m in ("F1_at_B", "AUC", "AP")}})
        write_csv(OUT / group / "dataset_summary.csv", ds_rows, ["method", "dataset", "seeds", "F1_at_B", "AUC", "AP"])
        macro = []
        for method in sorted({r["method"] for r in rows}):
            records = [r for r in ds_rows if r["method"] == method]
            macro.append({"method": method, "datasets": len(records),
                          **{m: float(np.mean([r[m] for r in records])) for m in ("F1_at_B", "AUC", "AP")}})
        write_csv(OUT / group / "macro_summary.csv", macro, ["method", "datasets", "F1_at_B", "AUC", "AP"])
        print(group, json.dumps(macro, indent=2), flush=True)


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["optimize", "baselines", "large", "large-variant", "summarize"])
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", default=["GCN", "GCN-LOF"])
    parser.add_argument("--variant", choices=VARIANTS, default="original")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.stage == "summarize":
        summarize()
        return
    large = args.stage.startswith("large")
    for ds in args.datasets or (LARGE if large else DATASETS):
        for seed in args.seeds or ([42, 7, 123] if large else SEEDS):
            if args.stage == "optimize":
                run_optimization(ds, seed)
            elif args.stage == "large-variant":
                run_large_variant(ds, seed, args.variant)
            else:
                for method in args.methods:
                    fit_baseline(method, ds, seed, large)


if __name__ == "__main__":
    main()
