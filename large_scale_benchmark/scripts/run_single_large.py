#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单任务: 算法 × 数据集 × 尺寸 (大规模实验, ≥10 万对象).
用法: python run_single_large.py --algo GCN --dataset nsl_kdd --size full
输出: results/{algo}/{dataset}/{size}/{metrics,topk_metrics,detection_results}.csv
      + run_info.json (状态/耗时/指标)
"""
import argparse
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import warnings

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent          # large_scale_benchmark
PROJ = ROOT.parent                                      # 仓库根

ALGOS = {
    "GCN": {
        "module": "GCN/detector.py",
        "kwargs": dict(k_neighbors=10, hidden1=128, hidden2=128,
                       epochs=200, lr=0.01, labeled_ratio=0.2,
                       random_state=42),
    },
    "GCN-LOF": {
        "module": "GCN-LOF/detector.py",
        "kwargs": dict(k_neighbors=10, hidden1=128, hidden2=128,
                       epochs=200, lr=0.01, labeled_ratio=0.2,
                       random_state=42, lof_neighbors=30,
                       lof_contamination="auto"),
    },
    "GAE": {
        "module": "GAE/detector.py",
        "kwargs": dict(),      # 论文参数 = GAE detector 默认值
    },
    "NMIGOD": {
        "module": "NE_GCN/detector.py",
        "kwargs": dict(),      # 论文参数 = 重构后 detector 默认值
    },
}


def import_algo(algo_name):
    cfg = ALGOS[algo_name]
    mod_name = f"_large_{algo_name.replace('-', '_').lower()}"
    spec = importlib.util.spec_from_file_location(
        mod_name, str(PROJ / cfg["module"]))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.AnomalyDetectionFramework, mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=list(ALGOS))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--size", required=True)
    args = ap.parse_args()

    data_dir = ROOT / "data" / args.dataset
    csv_path = data_dir / f"{args.size}.csv"
    out_dir = ROOT / "results" / args.algo / args.dataset / args.size
    out_dir.mkdir(parents=True, exist_ok=True)

    info = {"algo": args.algo, "dataset": args.dataset, "size": args.size,
            "status": "FAIL", "n": None, "device": None, "elapsed_sec": None,
            "metrics": None, "error": None}
    t0 = time.perf_counter()
    try:
        if not csv_path.exists():
            raise FileNotFoundError(str(csv_path))
        df = pd.read_csv(csv_path)
        info["n"] = len(df)
        FW, mod = import_algo(args.algo)

        fw = FW(**ALGOS[args.algo]["kwargs"])
        fw.df_raw = df
        fw.target_column = "label"
        fw.anomaly_values = ["1"]
        fw.output_folder = str(out_dir)
        info["device"] = str(fw.device)

        print(f"[{args.algo}/{args.dataset}/{args.size}] n={len(df)}, "
              f"device={fw.device}", flush=True)
        fw.preprocess_data()
        fw.train_model()
        fw.get_anomaly_scores()
        fw.optimize_threshold()
        y_pred = fw.calculate_metrics_and_topk()
        fw.save_results(y_pred)

        m = pd.read_csv(out_dir / "metrics.csv")
        info["metrics"] = {str(r["Metric"]): r["Value"]
                           for _, r in m.iterrows()}
        info["status"] = "OK"
        print(f"[OK] {args.algo}/{args.dataset}/{args.size} "
              f"metrics={info['metrics']}", flush=True)
    except Exception as e:
        info["status"] = "FAIL"
        info["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"[FAIL] {args.algo}/{args.dataset}/{args.size}: "
              f"{type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
    finally:
        info["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)
        print(f"[{info['status']}] {args.algo}/{args.dataset}/{args.size} "
              f"elapsed={info['elapsed_sec']}s", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
