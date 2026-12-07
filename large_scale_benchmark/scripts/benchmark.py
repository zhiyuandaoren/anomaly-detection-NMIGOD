#!/usr/bin/env python3
"""
单任务运行器: 算法 (GCN / GCN-LOF / NMIGOD) × 数据集 × 尺寸.

大规模纯计算优化 (不改算法数学):
  - kNN 图: N<=200k sklearn 精确 (n_jobs=-1), N>200k pynndescent 近似 (可复现 seed)
  - 邻接矩阵: CSR 稀疏张量 (spmm 数值等价, 速度远快于 COO)
  - GCN-LOF 的 LOF: N<=200k sklearn 精确, N>200k 基于近似邻居的 LOF (公式一致)
  - NMIGOD 的 NMI 分数: 分块计算 (数学一致, 避免 N*k*D*8B 内存)
  - 显存保护: fp32 优先 (与原文一致); 若检测到显存换页 (>5s/前向) 或 OOM,
    自动用 fp16 重试 (仅改变精度, 不改变计算路径); 仍失败则记录 VRAM_LIMIT
  - 小规模 (N<=800k) GPU OOM 时自动回退 CPU
"""
import argparse
import gc
import importlib.util
import json
import sys
import threading
import time
import types
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import warnings

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)

ROOT = Path(__file__).resolve().parent.parent          # large_scale_benchmark
PROJ_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))

from fast_backends import (fast_build_knn_graph, FastLOF, fp16_context)

ALGOS = {
    "GCN": {
        "module": "GCN/detector.py",
        "kwargs": dict(k_neighbors=15, hidden1=128, hidden2=128,
                       epochs=200, lr=0.01, labeled_ratio=0.2, random_state=42),
    },
    "GCN-LOF": {
        "module": "GCN-LOF/detector.py",
        "kwargs": dict(k_neighbors=15, hidden1=128, hidden2=128,
                       epochs=200, lr=0.01, labeled_ratio=0.2, random_state=42,
                       lof_neighbors=20, lof_contamination="auto"),
    },
    "NMIGOD": {
        "module": "NE_GCN/detector.py",
        "kwargs": dict(hidden1=128, hidden2=64, epochs=200, lr=0.01,
                       k_neighbors=10, labeled_ratio=0.2, random_state=42),
    },
}

SPILL_SEC = 5.0          # 单次前向超过此值视为显存换页
CPU_RETRY_MAX_N = 800_000


class VramLimitError(RuntimeError):
    """检测到 GPU 显存换页 (WDDM 溢出), 训练不可行."""


# ============================================================
# 显存换页守卫: 原地 patch GCNClassifier.forward (保持类身份,
# 兼容 detector 内部 Python2 风格的 super(GCNClassifier, self) 调用)
# ============================================================
def patch_classifier_forward(base_cls):
    orig_forward = base_cls.forward

    def guarded_forward(self, x, adj):
        if not hasattr(self, "_fwd_times"):
            self._fwd_times = []
        t0 = time.perf_counter()
        out = orig_forward(self, x, adj)
        dt = time.perf_counter() - t0
        self._fwd_times.append(dt)
        # 滚动窗口 (最近 3 次的中位数, 跳过首次的工作区初始化):
        # 训练全程持续监控, 中后期出现换页也能及时终止
        if len(self._fwd_times) >= 4:
            med = sorted(self._fwd_times[-3:])[1]
            if med > SPILL_SEC:
                raise VramLimitError(
                    f"GPU 显存换页: 前向 {med:.1f}s > {SPILL_SEC}s")
        return out

    base_cls.forward = guarded_forward
    return base_cls


# ============================================================
# 导入 detector 并应用大规模加速补丁
# ============================================================
_loaded = {}


def import_algo(algo_name):
    if algo_name in _loaded:
        return _loaded[algo_name]
    cfg = ALGOS[algo_name]
    mod_name = f"_bench_{algo_name.replace('-', '_').lower()}"
    spec = importlib.util.spec_from_file_location(
        mod_name, str(PROJ_ROOT / cfg["module"]))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)

    base_cls = mod.AnomalyDetectionFramework

    # 通用补丁: GCNClassifier.forward 加显存换页守卫 (原地 patch, 不改类身份)
    patch_classifier_forward(mod.GCNClassifier)

    # GCN-LOF: LOF 换为 FastLOF (小规模精确, 大规模近似)
    if algo_name == "GCN-LOF":
        mod.LocalOutlierFactor = FastLOF

    # 子类: 用快速 kNN 后端替换 _build_knn_graph
    class FastFramework(base_cls):
        def _build_knn_graph(self, X):
            return fast_build_knn_graph(self, X)

    # NMIGOD: NMI 分数分块计算 (数学与原实现一致)
    if algo_name == "NMIGOD":
        def _compute_nmi_scores_chunked(self, knn_indices, counts, ne_x):
            N = len(self.df_processed)
            D_num, D_cat = len(self.num_cols), len(self.cat_cols)
            D = D_num + D_cat
            k = knn_indices.shape[1]
            s_nmi = np.empty(N)
            chunk_rows = max(1, int(2_000_000 // max(k, 1)))
            for r0 in range(0, N, chunk_rows):
                r1 = min(r0 + chunk_rows, N)
                ii = np.repeat(np.arange(r0, r1), k)
                jj = knn_indices[r0:r1].ravel()
                I = np.zeros((len(ii), D), dtype=np.float64)
                for a_idx in range(D_num):
                    xi = self.X_num_norm[ii, a_idx]
                    xj = self.X_num_norm[jj, a_idx]
                    eps = self._eps_a[a_idx]
                    sv = self._num_sorted[a_idx]
                    lo = np.maximum(xi, xj) - eps
                    hi = np.minimum(xi, xj) + eps
                    lo_c = np.searchsorted(sv, lo, side="left")
                    hi_c = np.searchsorted(sv, hi, side="right")
                    I[:, a_idx] = np.maximum(hi_c - lo_c, 0).astype(np.float64)
                for c_idx in range(D_cat):
                    a_col = D_num + c_idx
                    codes_i = self._cat_codes[ii, c_idx]
                    codes_j = self._cat_codes[jj, c_idx]
                    same = codes_i == codes_j
                    I[same, a_col] = self._cat_sizes[c_idx][codes_i[same]]
                n_i = counts[ii]
                n_j = counts[jj]
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where((n_i > 0) & (n_j > 0) & (I > 0),
                                     (I * N) / (n_i * n_j), 1.0)
                    term = (I / N) * np.log2(ratio)
                term[I <= 0] = 0.0
                term[~(np.isfinite(term))] = 0.0
                nmi_pair = term.sum(axis=1)
                ne_i = ne_x[ii]
                ne_j = ne_x[jj]
                denom = np.sqrt(np.maximum(ne_i * ne_j, 1e-12))
                w = nmi_pair / denom
                w_mat = w.reshape(r1 - r0, k)
                s_nmi[r0:r1] = 1.0 - w_mat.mean(axis=1)
            s_nmi = np.clip(s_nmi, 0.0, 1.0)
            print(f"[*] NMI 无监督分数完成 (分块): 范围 "
                  f"[{s_nmi.min():.4f}, {s_nmi.max():.4f}], 均值 {s_nmi.mean():.4f}")
            return s_nmi

        FastFramework._compute_nmi_scores = _compute_nmi_scores_chunked

    _loaded[algo_name] = (FastFramework, mod)
    return _loaded[algo_name]


# ============================================================
# 工具: 阶段计时 / RSS 采样
# ============================================================
STAGE_METHODS = [
    "preprocess_data", "train_model", "get_anomaly_scores",
    "optimize_threshold", "calculate_metrics_and_topk", "save_results",
    # NMIGOD 子阶段
    "_compute_attribute_statistics", "_compute_neighborhood_entropy",
    "_build_knn_graph", "_compute_nmi_scores", "_split_data",
]


def instrument(fw):
    fw.stage_times = {}
    cls = type(fw)
    for name in STAGE_METHODS:
        if not hasattr(cls, name):
            continue
        orig = getattr(cls, name)

        def make(orig_fn, nm):
            def wrapped(self, *a, **k):
                t0 = time.perf_counter()
                try:
                    return orig_fn(self, *a, **k)
                finally:
                    self.stage_times[nm] = time.perf_counter() - t0
            return wrapped

        setattr(fw, name, types.MethodType(make(orig, name), fw))


def start_rss_sampler():
    import psutil
    proc = psutil.Process()
    holder = {"rss": 0}
    stop = threading.Event()

    def _sample():
        while not stop.is_set():
            try:
                holder["rss"] = max(holder["rss"], proc.memory_info().rss)
            except Exception:
                pass
            time.sleep(0.5)

    threading.Thread(target=_sample, daemon=True).start()
    return holder, stop


# ============================================================
# 主流程
# ============================================================
def run_pipeline(fw, df, out_dir, half, attempt, classifier_cls=None):
    fw.df_raw = df
    fw.target_column = "label"
    fw.anomaly_values = ["1"]
    fw.output_folder = str(out_dir)
    fw._half_mode = half
    instrument(fw)
    print(f"[attempt {attempt}] 精度={'fp16' if half else 'fp32'}, "
          f"device={fw.device}")

    if half:
        with fp16_context(classifier_cls=classifier_cls):
            fw.preprocess_data()
            fw.train_model()
            fw.get_anomaly_scores()
    else:
        fw.preprocess_data()
        fw.train_model()
        fw.get_anomaly_scores()
    fw.optimize_threshold()
    y_pred = fw.calculate_metrics_and_topk()
    fw.save_results(y_pred)
    return fw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=list(ALGOS))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--size", required=True, help="尺寸标签, 如 n100000 / full")
    ap.add_argument("--force-fp16", action="store_true",
                    help="强制 fp16 (测试用)")
    args = ap.parse_args()

    data_dir = ROOT / "data" / args.dataset
    csv_path = data_dir / f"{args.size}.csv"
    out_dir = ROOT / "results" / args.algo / args.dataset / args.size
    out_dir.mkdir(parents=True, exist_ok=True)

    info = {
        "algo": args.algo, "dataset": args.dataset, "size": args.size,
        "status": "FAIL", "n": None, "precision": None, "device": None,
        "attempts": 0, "stage_times": {}, "elapsed_sec": None,
        "rss_peak_mb": None, "gpu_peak_mb": None,
        "knn_backend": None, "lof_backend": None,
        "metrics": None, "error": None,
    }
    rss_holder, rss_stop = start_rss_sampler()
    t_start = time.perf_counter()
    df = None
    last_fw = None

    try:
        if not csv_path.exists():
            raise FileNotFoundError(str(csv_path))
        df = pd.read_csv(csv_path)
        info["n"] = len(df)
        N = len(df)
        FastFramework, mod = import_algo(args.algo)
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

        # 尝试顺序: fp32 (GPU) → fp16 (GPU) → CPU (仅小规模)
        # 显存预估明显放不下 fp32 时直接跳过 fp32 尝试 (节省 kNN 等前期开销)
        if args.force_fp16:
            attempts = [(True, None)]
        else:
            attempts = []
            fp32_feasible = True
            if torch.cuda.is_available():
                from fast_backends import estimate_gpu_bytes
                D_est = 130  # 122 特征 + LOF/NE 增强列的上界
                free = torch.cuda.mem_get_info()[0]
                fp32_need = estimate_gpu_bytes(N, D_est, 15, half=False)
                fp32_feasible = fp32_need <= 0.8 * free
                if not fp32_feasible:
                    print(f"[info] fp32 显存预估 {fp32_need/1e9:.1f}GB > "
                          f"0.8×{free/1e9:.1f}GB, 跳过 fp32 直接尝试 fp16")
            if fp32_feasible:
                attempts.append((False, None))
            if torch.cuda.is_available():
                attempts.append((True, None))
            if N <= CPU_RETRY_MAX_N:
                attempts.append((False, "cpu"))

        for attempt_no, (half, dev_override) in enumerate(attempts, 1):
            info["attempts"] = attempt_no
            try:
                fw = FastFramework(**ALGOS[args.algo]["kwargs"])
                if dev_override == "cpu":
                    fw.device = torch.device("cpu")
                run_pipeline(fw, df, out_dir, half, attempt_no,
                             classifier_cls=mod.GCNClassifier)
                # 成功: 收集指标
                m = pd.read_csv(out_dir / "metrics.csv")
                info["metrics"] = {r["Metric"]: r["Value"]
                                   for _, r in m.iterrows()}
                info["status"] = "OK"
                info["precision"] = "fp16" if half else "fp32"
                info["device"] = str(fw.device)
                last_fw = fw
                break
            except VramLimitError as e:
                print(f"[attempt {attempt_no}] 显存换页/溢出: {e}")
                info["error"] = str(e)
                last_fw = fw
                del fw
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            except RuntimeError as e:
                msg = str(e)
                if ("out of memory" in msg or "CUDA error" in msg
                        or "显存换页" in msg):
                    print(f"[attempt {attempt_no}] 显存问题: {msg[:150]}")
                    info["error"] = msg[:300]
                    del fw
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                raise
        else:
            # 所有尝试均失败
            info["status"] = ("VRAM_LIMIT"
                              if torch.cuda.is_available() and info["attempts"] >= 2
                              else "GPU_OOM")
            if last_fw is not None:
                info["stage_times"] = getattr(last_fw, "stage_times", {})
                info["knn_backend"] = getattr(last_fw, "_knn_backend_used", None)

    except Exception as e:
        info["status"] = "FAIL"
        info["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"[FAIL] {type(e).__name__}: {e}")
        traceback.print_exc()

    finally:
        info["elapsed_sec"] = round(time.perf_counter() - t_start, 1)
        rss_stop.set()
        info["rss_peak_mb"] = round(rss_holder["rss"] / 1e6, 1)
        if torch.cuda.is_available():
            info["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
        if last_fw is not None and info["status"] == "OK":
            info["stage_times"] = last_fw.stage_times
            info["knn_backend"] = getattr(last_fw, "_knn_backend_used", None)
            info["lof_backend"] = getattr(FastLOF, "_last_backend", None)
        # LOF 后端记录 (FastLOF.fit 写入)
        info["lof_backend"] = getattr(FastLOF, "_last_backend", None)
        with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)
        print(f"[{info['status']}] {args.algo}/{args.dataset}/{args.size} "
              f"elapsed={info['elapsed_sec']}s")
        del df, last_fw
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
