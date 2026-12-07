#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
汇总大规模实验结果 → 论文表格数据 (打印 F1/AUC/耗时 矩阵)。
用法: python summary_paper_large.py
"""
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

ALGOS = ["GCN", "GCN-LOF", "GAE", "NMIGOD"]
DATASETS = [("nsl_kdd", "full"), ("creditcard", "n200000"),
            ("skin", "n200000"), ("covertype", "n200000"),
            ("kddcup99", "n100000")]

print(f"{'dataset':<12} " + "".join(f"{a:>18}" for a in ALGOS))
for ds, size in DATASETS:
    cells = []
    for algo in ALGOS:
        p = RESULTS / algo / ds / size / "run_info.json"
        if not p.exists():
            cells.append("MISSING")
            continue
        info = json.loads(p.read_text(encoding="utf-8"))
        if info.get("status") != "OK":
            cells.append(f"{info.get('status')}/{info.get('elapsed_sec', 0):.0f}s")
            continue
        m = info.get("metrics", {})
        cells.append(f"F1={m.get('F1-Score', '?')} "
                     f"AUC={m.get('AUC', '?')} "
                     f"({info.get('elapsed_sec', 0):.0f}s)")
    print(f"{ds:<12} " + "".join(f"{c:>18}" for c in cells))

print("\n--- tex 表格行 (F1 / AUC) ---")
for ds, size in DATASETS:
    f1s, aucs, times = [], [], []
    for algo in ALGOS:
        p = RESULTS / algo / ds / size / "run_info.json"
        info = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        if info.get("status") == "OK" and info.get("metrics"):
            f1s.append(f"{info['metrics']['F1-Score']:.4f}")
            aucs.append(f"{info['metrics']['AUC']:.4f}")
            times.append(int(info.get("elapsed_sec", 0)))
        else:
            f1s.append("--"); aucs.append("--"); times.append(0)
    print(f"  {ds} & " + " & ".join(f1s) + " \\\\")
    print(f"       & " + " & ".join(aucs) + " \\\\")
    print(f"  times: {times}")
