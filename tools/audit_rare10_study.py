"""Audit sample identities, split fairness, nested selection, and saved metrics."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from run_multiseed import DATASETS, SEEDS
from run_rare10_study import DATA, LARGE, OUT, PROTOCOL, VARIANTS, metrics, source, split, write_csv


def summarize_unsupervised():
    for method in ("NIEOD", "ADFNR", "DASOD"):
        for ds in DATASETS:
            path = OUT / "unsupervised" / method / "one_run" / ds / "detection_results.csv"
            scored = pd.read_csv(path)
            data = pd.read_csv(source(ds))
            y = data["class"].eq("anomaly").to_numpy(dtype=int)
            assert np.array_equal(scored.Original_Index, np.arange(len(y)))
            assert np.array_equal(scored.True_Label, y)
            scores = scored.Anomaly_Score.to_numpy(dtype=float)
            assert np.isfinite(scores).all()
            for seed in SEEDS:
                labeled, evaluation = split(y, seed)
                budget = max(1, math.ceil(y[labeled].sum() * len(evaluation) / len(labeled)))
                folder = OUT / "main" / method / f"seed{seed}" / ds
                folder.mkdir(parents=True, exist_ok=True)
                row = {"protocol": PROTOCOL, "method": method, "dataset": ds,
                       "seed": seed, "n_objects": len(y), "n_anomalies": int(y.sum()),
                       "anomaly_ratio": float(y.mean()), "n_labeled": len(labeled),
                       "n_labeled_anomalies": int(y[labeled].sum()), "n_evaluation": len(evaluation),
                       "data_sha256": hashlib.sha256(source(ds).read_bytes()).hexdigest(),
                       "elapsed_seconds": None, "score_file": str(path),
                       **metrics(y[evaluation], scores[evaluation], budget)}
                (folder / "metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")


def audit(allow_partial=False):
    checks = []
    have_legacy_large = (DATA / "large/manifest.csv").is_file()
    for large in ((False, True) if have_legacy_large else (False,)):
        root = DATA / ("large" if large else "")
        with (root / "manifest.csv").open(newline="", encoding="utf-8") as stream:
            manifest = list(csv.DictReader(stream))
        for row in manifest:
            path = root / row["file"]
            data = pd.read_csv(path)
            src = pd.read_csv(DATA.parent / row["source"], low_memory=False)
            indices = json.loads((root / row["index_file"]).read_text(encoding="utf-8"))
            label, positive = ("label", "1") if large else ("class", "anomaly")
            y = data[label].astype(str).eq(positive).to_numpy(dtype=int)
            src_y = src[label].astype(str).eq(positive).to_numpy(dtype=int)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
            assert hashlib.sha256((DATA.parent / row["source"]).read_bytes()).hexdigest() == row["source_sha256"]
            pd.testing.assert_frame_equal(data, src.iloc[indices].reset_index(drop=True))
            assert set(np.flatnonzero(src_y == 0)).issubset(indices)
            assert y.mean() <= .1 + 1e-12
            assert len(data) == int(row["objects"]) and y.sum() == int(row["anomalies"])
            checks.append({"check": "sample_identity_and_prevalence", "dataset": row["dataset"],
                           "group": "large" if large else "main", "result": "pass"})
    expected = {(m, ds, seed) for m in ("NE-GCN", "NE-GCN-original", "GCN", "GCN-LOF", "NIEOD", "ADFNR", "DASOD")
                for ds in DATASETS for seed in SEEDS}
    observed = set()
    for path in (OUT / "main").glob("*/seed*/*/metrics.json"):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r["method"] not in {k[0] for k in expected}:
            continue
        observed.add((r["method"], r["dataset"], r["seed"]))
        data = pd.read_csv(source(r["dataset"]))
        assert r["data_sha256"] == hashlib.sha256(source(r["dataset"]).read_bytes()).hexdigest()
        y = data["class"].eq("anomaly").to_numpy(dtype=int)
        labeled, evaluation = split(y, r["seed"])
        budget = max(1, math.ceil(y[labeled].sum() * len(evaluation) / len(labeled)))
        assert r["budget"] == budget
        scores_file = Path(r["score_file"]) if "score_file" in r else path.parent / "scores.csv"
        scored = pd.read_csv(scores_file)
        assert np.isfinite(scored.Anomaly_Score.to_numpy()).all()
        assert np.array_equal(scored.True_Label, y)
        assert np.array_equal(scored.Original_Index, np.arange(len(y)))
        if r["method"] in ("NE-GCN", "NE-GCN-original", "GCN", "GCN-LOF"):
            assert np.array_equal(np.flatnonzero(scored.Split.eq("train")), labeled)
            assert np.array_equal(np.flatnonzero(scored.Split.eq("unlabeled")), evaluation)
        values = metrics(y[evaluation], scored.Anomaly_Score.to_numpy()[evaluation], r["budget"])
        for metric in ("F1_at_B", "AUC", "AP"):
            assert abs(r[metric] - values[metric]) < 1e-10
        if r["method"] == "NE-GCN":
            audit = json.loads(Path(r["selection_file"]).read_text(encoding="utf-8"))
            assert audit["data_sha256"] == r["data_sha256"]
            assert audit["outer_labeled_indices"] == labeled.tolist()
            assert audit["outer_evaluation_indices"] == evaluation.tolist()
            assert audit["selected_variant"] == r["selected_variant"]
            selected = max(VARIANTS, key=lambda v: (audit["candidates"][v]["validation_AP"], -VARIANTS.index(v)))
            assert selected == r["selected_variant"]
            for record in audit["candidates"].values():
                assert record["data_sha256"] == r["data_sha256"]
                seen = []
                for fold in record["folds"]:
                    tr, va = set(fold["train"]), set(fold["validation"])
                    assert not tr.intersection(va)
                    assert tr.union(va) == set(labeled)
                    assert not tr.union(va).intersection(evaluation)
                    seen.extend(fold["validation"])
                assert sorted(seen) == sorted(labeled)
        checks.append({"check": "split_alignment_metrics_and_selection", "dataset": r["dataset"],
                       "group": r["method"] + "/" + str(r["seed"]), "result": "pass"})
    if not allow_partial:
        assert observed == expected, f"Incomplete main grid: {len(observed)}/{len(expected)}"
    large_expected = {(m, ds, seed) for m in ("NE-GCN", "NE-GCN-original", "GCN", "GCN-LOF")
                      for ds in LARGE for seed in (42, 7, 123)}
    large_observed = set()
    transfer_file = OUT / "large_transfer_selection.json"
    transfer = json.loads(transfer_file.read_text(encoding="utf-8")) if transfer_file.exists() else None
    for path in (OUT / "large").glob("*/seed*/*/metrics.json") if have_legacy_large else ():
        r = json.loads(path.read_text(encoding="utf-8"))
        large_observed.add((r["method"], r["dataset"], r["seed"]))
        input_path = source(r["dataset"], True)
        assert r["data_sha256"] == hashlib.sha256(input_path.read_bytes()).hexdigest()
        data = pd.read_csv(input_path, low_memory=False)
        y = data["label"].astype(str).eq("1").to_numpy(dtype=int)
        labeled, evaluation = split(y, r["seed"])
        scored = pd.read_csv(path.parent / "scores.csv")
        assert np.array_equal(scored.True_Label, y)
        assert np.array_equal(scored.Original_Index, np.arange(len(y)))
        assert np.array_equal(np.flatnonzero(scored.Split.eq("train")), labeled)
        assert np.array_equal(np.flatnonzero(scored.Split.eq("unlabeled")), evaluation)
        budget = max(1, math.ceil(y[labeled].sum() * len(evaluation) / len(labeled)))
        assert budget == r["budget"]
        values = metrics(y[evaluation], scored.Anomaly_Score.to_numpy()[evaluation], budget)
        for metric in ("F1_at_B", "AUC", "AP"):
            assert abs(r[metric] - values[metric]) < 1e-10
        if r["method"] == "NE-GCN":
            assert transfer and r["selected_variant"] == transfer["selected_variant"]
            assert r["large_variant_fixed_from_main_validation"]
        checks.append({"check": "large_split_alignment_metrics_and_transfer", "dataset": r["dataset"],
                       "group": r["method"] + "/" + str(r["seed"]), "result": "pass"})
    if have_legacy_large and not allow_partial:
        assert large_observed == large_expected, f"Incomplete large grid: {len(large_observed)}/{len(large_expected)}"
    write_csv(OUT / "audit_checks.csv", checks, ["check", "dataset", "group", "result"])
    print(f"Passed {len(checks)} checks; main grid {len(observed)}/{len(expected)}")
    if have_legacy_large:
        print(f"Earlier large grid {len(large_observed)}/{len(large_expected)}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--unsupervised", action="store_true")
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args()
    if args.unsupervised:
        summarize_unsupervised()
    audit(args.allow_partial)
