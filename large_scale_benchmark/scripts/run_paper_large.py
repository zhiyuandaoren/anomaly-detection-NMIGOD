#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大规模实验编排 (论文 Large-Scale Evaluation):
  GCN / GCN-LOF / GAE / NMIGOD × 5 个 ≥10 万行数据集, 逐个顺序运行;
  单任务超时 (默认 7200s) 记为 TIMEOUT 并跳过 (ADFNR/NIEOD/DASOD 为 O(n²)
  NRS/FCA 方法, 大规模不可行, 本实验直接排除并在论文中说明)。
用法: python run_paper_large.py [--algo GCN] [--dataset nsl_kdd] [--size full]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

DATASETS = [
    ("nsl_kdd", "full"),        # 125,973 (混合 41 维)
    ("creditcard", "n200000"),  # 200,000 (数值 29 维, 0.17% 异常)
    ("skin", "n200000"),        # 200,000 (数值 3 维)
    ("covertype", "n200000"),   # 200,000 (混合 54 维)
    ("kddcup99", "n100000"),    # 100,000 (混合 41 维, 高异常率)
]
ALGOS = ["GCN", "GCN-LOF", "GAE", "NMIGOD"]
TIMEOUT_SEC = 7200        # 单任务 2 小时 (GCN/GCN-LOF/NMIGOD)
GAE_TIMEOUT_SEC = 1200    # GAE 20 分钟 (OPTICS 清洗在 ≥10 万行上近 O(n²))
GAE_SKIP_ALL = False      # GAE 首任务超时后, 跳过其余 GAE 任务


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=ALGOS, default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--size", default=None)
    args = ap.parse_args()

    if args.algo:
        jobs = [(args.algo, d, s) for d, s in DATASETS
                if (args.dataset is None or d == args.dataset)
                and (args.size is None or s == args.size)]
    else:
        jobs = [(a, d, s) for a in ALGOS for d, s in DATASETS]

    log = ROOT / "logs" / "paper_large_run.log"
    log.parent.mkdir(exist_ok=True)
    global GAE_SKIP_ALL
    t_all = time.perf_counter()
    with open(log, "a", encoding="utf-8") as fh:
        for i, (algo, ds, size) in enumerate(jobs, 1):
            out_dir = ROOT / "results" / algo / ds / size
            # 断点续传: 已有成功结果的任务直接跳过
            if (out_dir / "run_info.json").exists():
                prev = json.loads((out_dir / "run_info.json").read_text(
                    encoding="utf-8"))
                if prev.get("status") == "OK":
                    line = (f"[{i}/{len(jobs)}] {algo}/{ds}/{size} "
                            f"SKIP (已有结果 "
                            f"F1={prev.get('metrics', {}).get('F1-Score')})")
                    print(line, flush=True)
                    fh.write(line + "\n")
                    continue
            if algo == "GAE" and GAE_SKIP_ALL:
                line = f"[{i}/{len(jobs)}] {algo}/{ds}/{size} SKIP (GAE 超时, 全部跳过)"
                print(line, flush=True)
                fh.write(line + "\n")
                (ROOT / "results" / algo / ds / size).mkdir(parents=True,
                                                            exist_ok=True)
                (ROOT / "results" / algo / ds / size / "run_info.json").write_text(
                    json.dumps({"algo": algo, "dataset": ds, "size": size,
                                "status": "SKIP_GAE_TIMEOUT",
                                "elapsed_sec": 0}),
                    encoding="utf-8")
                continue
            budget = GAE_TIMEOUT_SEC if algo == "GAE" else TIMEOUT_SEC
            out_dir = ROOT / "results" / algo / ds / size
            t0 = time.perf_counter()
            line = f"[{i}/{len(jobs)}] {algo}/{ds}/{size} ..."
            print(line, flush=True)
            fh.write(line + "\n")
            try:
                r = subprocess.run(
                    [sys.executable, "run_single_large.py",
                     "--algo", algo, "--dataset", ds, "--size", size],
                    cwd=str(SCRIPTS), timeout=budget,
                    capture_output=True, text=True,
                    encoding="utf-8", errors="replace")
                out_txt = (r.stdout or "") + (r.stderr or "")
                if r.returncode != 0:
                    line = (f"    FAIL (exit {r.returncode}): "
                            f"{out_txt[-300:]}")
                    print(line, flush=True)
                    fh.write(line + "\n")
                else:
                    # 读取 run_info.json 摘要
                    info_p = out_dir / "run_info.json"
                    if info_p.exists():
                        info = json.loads(info_p.read_text(encoding="utf-8"))
                        line = (f"    {info['status']} "
                                f"elapsed={info['elapsed_sec']}s "
                                f"metrics={info.get('metrics')}")
                    else:
                        line = "    OK (无 run_info.json)"
                    print(line, flush=True)
                    fh.write(line + "\n")
            except subprocess.TimeoutExpired:
                line = f"    TIMEOUT >{budget}s, 跳过"
                print(line, flush=True)
                fh.write(line + "\n")
                (out_dir / "run_info.json").write_text(
                    json.dumps({"algo": algo, "dataset": ds, "size": size,
                                "status": "TIMEOUT",
                                "elapsed_sec": budget}),
                    encoding="utf-8")
                if algo == "GAE":
                    GAE_SKIP_ALL = True
            elapsed = time.perf_counter() - t0
            fh.write(f"    (job wall {elapsed:.0f}s)\n")
    print(f"\n=== 全部完成, 总用时 "
          f"{(time.perf_counter() - t_all) / 60:.1f} min ===")


if __name__ == "__main__":
    main()
