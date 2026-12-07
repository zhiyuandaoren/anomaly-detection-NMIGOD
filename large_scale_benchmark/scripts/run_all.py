#!/usr/bin/env python3
"""
实验驱动器: 依次运行所有 (算法 × 数据集 × 尺寸) 任务, 每个任务独立子进程:
  - 子进程隔离: 单任务崩溃/内存泄漏不影响后续任务
  - 超时控制: 单任务超时 (默认 3000s) 判为 TIMEOUT (即算法在该规模的时间极限)
  - 断点续跑: 已存在 run_info.json 且 status=OK 的任务自动跳过
  - 结果汇总: results/summary.csv 实时追加

用法:
  python scripts/run_all.py                 # 全部
  python scripts/run_all.py --algo GCN      # 单算法
  python scripts/run_all.py --dry-run       # 只列出任务
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
ALGO_ORDER = ["GCN", "GCN-LOF", "NMIGOD"]
TIMEOUT_SEC = 3000


def build_jobs(manifest):
    jobs = []
    # 数据集顺序: 从小到大 (大规模数据集最后跑, 便于尽早看到结果)
    order = sorted(manifest, key=lambda dataset: manifest[dataset]["n_total"])
    for ds in order:
        if ds not in manifest:
            continue
        for size in manifest[ds]["sizes"]:
            tag = "full" if size == manifest[ds]["n_total"] else f"n{size}"
            for algo in ALGO_ORDER:
                jobs.append((algo, ds, tag, size))
    return jobs


def job_done(info_path):
    if not info_path.exists():
        return False
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    # 只有明确成功或明确记录极限的结果才算完成 (FAIL 允许重跑)
    return info.get("status") in ("OK", "VRAM_LIMIT", "GPU_OOM")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default=None, help="只跑指定算法 (GCN/GCN-LOF/NMIGOD)")
    ap.add_argument("--dataset", default=None, help="只跑指定数据集")
    ap.add_argument("--timeout", type=int, default=TIMEOUT_SEC,
                    help="单任务超时秒数")
    ap.add_argument("--dry-run", action="store_true", help="只列出任务")
    args = ap.parse_args()

    manifest = json.loads(
        (ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    jobs = build_jobs(manifest)
    if args.algo:
        jobs = [j for j in jobs if j[0] == args.algo]
    if args.dataset:
        jobs = [j for j in jobs if j[1] == args.dataset]

    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    summary_path = ROOT / "results" / "summary.csv"

    todo = []
    for algo, ds, tag, size in jobs:
        info_path = ROOT / "results" / algo / ds / tag / "run_info.json"
        if job_done(info_path):
            print(f"[skip] {algo}/{ds}/{tag} 已完成")
            continue
        todo.append((algo, ds, tag, size))
    print(f"待运行任务: {len(todo)} / 总计 {len(jobs)}")

    if args.dry_run:
        for j in todo:
            print(f"  {j[0]:8s} {j[1]:12s} {j[2]:>10s}")
        return

    results = []
    for i, (algo, ds, tag, size) in enumerate(todo, 1):
        cmd = [sys.executable, str(ROOT / "scripts" / "benchmark.py"),
               "--algo", algo, "--dataset", ds, "--size", tag]
        log_file = log_dir / f"{algo}_{ds}_{tag}.log"
        t0 = time.time()
        print(f"\n[{i}/{len(todo)}] {algo}/{ds}/{tag} (N={size:,}) 开始...",
              flush=True)
        with open(log_file, "w", encoding="utf-8", errors="replace") as lf:
            try:
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                      timeout=args.timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = -1
                lf.write(f"\n[TIMEOUT] 超过 {args.timeout}s\n")
        elapsed = time.time() - t0

        info_path = ROOT / "results" / algo / ds / tag / "run_info.json"
        if rc == 0 and info_path.exists():
            info = json.loads(info_path.read_text(encoding="utf-8"))
        else:
            info = {"algo": algo, "dataset": ds, "size": tag, "n": size,
                    "status": "TIMEOUT" if rc == -1 else f"CRASH(rc={rc})",
                    "elapsed_sec": round(elapsed, 1), "stage_times": {},
                    "metrics": None, "error": None, "precision": None,
                    "device": None, "knn_backend": None, "lof_backend": None,
                    "rss_peak_mb": None, "gpu_peak_mb": None}
            (ROOT / "results" / algo / ds / tag).mkdir(
                parents=True, exist_ok=True)
            info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                 encoding="utf-8")

        row = {
            "algo": info.get("algo", algo),
            "dataset": info.get("dataset", ds),
            "size": info.get("size", tag),
            "n": info.get("n", size),
            "status": info.get("status"),
            "precision": info.get("precision"),
            "device": info.get("device"),
            "knn_backend": info.get("knn_backend"),
            "lof_backend": info.get("lof_backend"),
            "elapsed_sec": info.get("elapsed_sec"),
            "rss_peak_mb": info.get("rss_peak_mb"),
            "gpu_peak_mb": info.get("gpu_peak_mb"),
            "Precision": (info.get("metrics") or {}).get("Precision"),
            "Recall": (info.get("metrics") or {}).get("Recall"),
            "F1": (info.get("metrics") or {}).get("F1-Score"),
            "AUC": (info.get("metrics") or {}).get("AUC"),
            "stage_preprocess": info.get("stage_times", {}).get("preprocess_data"),
            "stage_train": info.get("stage_times", {}).get("train_model"),
            "stage_knn": info.get("stage_times", {}).get("_build_knn_graph"),
            "stage_score": info.get("stage_times", {}).get("get_anomaly_scores"),
            "error": (info.get("error") or "")[:200],
        }
        results.append(row)
        # 实时写 summary (UTF-8 BOM 便于 Excel 打开)
        import csv as _csv
        keys = list(row.keys())
        with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
            w = _csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(results)
        print(f"  -> {row['status']} ({elapsed:.0f}s) "
              f"AUC={row['AUC']}", flush=True)

    print(f"\n=== 全部完成: {len(results)} 个结果 → {summary_path} ===")


if __name__ == "__main__":
    main()
