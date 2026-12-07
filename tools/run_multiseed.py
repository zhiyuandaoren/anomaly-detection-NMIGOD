#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多随机划分重跑 (半监督方法: GCN / GCN-LOF / NMIGOD 及其 5 个消融变体)
=====================================================================
每个 (方法, 种子, 数据集) 用同一分层标注划分 (random_state=seed),
保存 detection_results.csv (逐对象分数 + Split) 及各次运行的指标。

输出: results_unified_gcn_only/runs/<method>/seed<s>/<ds>/detection_results.csv

用法:
  python tools/run_multiseed.py                    # 全部方法 × 全部种子
  python tools/run_multiseed.py NMIGOD-full GCN    # 仅指定方法
"""
import contextlib
import importlib.util
import io
import os
import sys
import time
import traceback
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results_unified_gcn_only", "runs")
SEEDS = [42, 7, 123, 2024, 31]
DATASETS = [
    "breast-cancer", "diabetes", "hcv_v2", "horse", "ilpd", "parkinsons", "zoo",
    "banknote", "cmc", "dermatology", "heart", "iris", "mammographic_mass",
    "raisin", "statlog_australian_v2", "wine",
    "car", "kr_vs_kp", "mushroom", "nursery",
]
FILE_MAP = {"breast-cancer": "breast-cancer-wisconsin.csv"}

GCN_KW = dict(k_neighbors=10, hidden1=128, hidden2=128, epochs=200,
              lr=0.01, labeled_ratio=0.2, dropout=0.5, weight_decay=5e-4)
METHODS = {
    # name: (detector path, init kwargs)
    "GCN":            ("GCN/detector.py", dict(GCN_KW)),
    "GCN-LOF":        ("GCN-LOF/detector.py", dict(GCN_KW, lof_neighbors=10)),
    "NMIGOD-full":    ("NE_GCN/detector.py", dict(GCN_KW)),
    "NMIGOD-noAda":   ("NE_GCN/detector.py", dict(GCN_KW, use_adaptive_radius=False)),
    "NMIGOD-noNE":    ("NE_GCN/detector.py", dict(GCN_KW, use_ne_augment=False)),
    "NMIGOD-noPrune": ("NE_GCN/detector.py", dict(GCN_KW, prune_nmi_edges=False)),
    # 诊断: HEOM → 欧氏 one-hot kNN (其余同 full)
    "NMIGOD-noHEOM":  ("NE_GCN/detector.py", dict(GCN_KW, use_heom_distance=False)),
    # 诊断: 自适应半径、NE、NMI 剪枝和 HEOM 均关闭
    "NMIGOD-base":    ("NE_GCN/detector.py", dict(GCN_KW, use_adaptive_radius=False,
                                                  use_ne_augment=False,
                                                  prune_nmi_edges=False,
                                                  use_heom_distance=False)),
}
# 邻域大小 k 敏感性 (k=10 即 NMIGOD-full)
for _k in (5, 15, 20, 30):
    METHODS[f"NMIGOD-k{_k}"] = ("NE_GCN/detector.py", dict(GCN_KW, k_neighbors=_k))

_CLASS_CACHE = {}


def load_class(rel_path):
    if rel_path not in _CLASS_CACHE:
        name = "det_" + rel_path.replace("/", "_").replace("-", "_").replace(".", "_")
        spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel_path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _CLASS_CACHE[rel_path] = mod.AnomalyDetectionFramework
    return _CLASS_CACHE[rel_path]


def run_one(method, seed, ds):
    rel, kw = METHODS[method]
    out_dir = os.path.join(OUT, method, f"seed{seed}", ds)
    if os.path.exists(os.path.join(out_dir, "detection_results.csv")):
        return "skip"
    os.makedirs(out_dir, exist_ok=True)
    FW = load_class(rel)
    fw = FW(random_state=seed, **kw)
    fw.df_raw = pd.read_csv(os.path.join(ROOT, "datasets", FILE_MAP.get(ds, ds + ".csv")))
    fw.target_column = "class"
    fw.anomaly_values = ["anomaly"]
    fw.output_folder = out_dir
    with contextlib.redirect_stdout(io.StringIO()):
        fw.preprocess_data()
        fw.train_model()
        fw.get_anomaly_scores()
        fw.optimize_threshold()
        y_pred = fw.calculate_metrics_and_topk()
        fw.save_results(y_pred)
    return "ok"


def main():
    methods = sys.argv[1:] or list(METHODS)
    t0 = time.time()
    for method in methods:
        for seed in SEEDS:
            t1 = time.time()
            n_fail = 0
            for ds in DATASETS:
                try:
                    run_one(method, seed, ds)
                except Exception:
                    n_fail += 1
                    print(f"[FAIL] {method} seed{seed} {ds}\n{traceback.format_exc()}",
                          flush=True)
            print(f"[{method}] seed{seed} done in {time.time() - t1:.0f}s "
                  f"(fail={n_fail}); total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
