#!/usr/bin/env python3
"""
汇总所有 run_info.json → 汇总表 + 图表:
  1. results/summary_report.md  — 全量表 (算法×数据集×尺寸: 状态/耗时/内存/AUC)
  2. results/figures/time_vs_n.png     — 运行时间 vs N (log-log, KDDCup99 主曲线)
  3. results/figures/auc_vs_n.png      — AUC vs N (精度随规模)
  4. results/figures/limit_overview.png — 各算法×数据集最大可行规模 (极限总览)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- dataviz skill 调色板 (light mode) ----------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
CAT = {"GCN": "#2a78d6", "GCN-LOF": "#eb6834", "NMIGOD": "#1baf7a"}
DS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
DS_NAMES = {
    "nsl_kdd": "NSL-KDD", "creditcard": "CreditCard", "skin": "Skin",
    "covertype": "Covertype", "kddcup99": "KDDCup99",
}
DS_ORDER = ["nsl_kdd", "creditcard", "skin", "covertype", "kddcup99"]

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.linewidth": 1.0, "lines.linewidth": 2.0,
    "legend.frameon": False, "legend.labelcolor": INK2,
})


def load_df():
    rows = []
    for p in sorted(RESULTS.glob("*/*/*/run_info.json")):
        try:
            info = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows.append({
            "algo": info.get("algo"), "dataset": info.get("dataset"),
            "size": info.get("size"), "n": info.get("n"),
            "status": info.get("status"), "precision": info.get("precision"),
            "device": info.get("device"), "knn_backend": info.get("knn_backend"),
            "lof_backend": info.get("lof_backend"),
            "elapsed_sec": info.get("elapsed_sec"),
            "rss_peak_mb": info.get("rss_peak_mb"),
            "gpu_peak_mb": info.get("gpu_peak_mb"),
            "t_pre": info.get("stage_times", {}).get("preprocess_data"),
            "t_train": info.get("stage_times", {}).get("train_model"),
            "t_knn": info.get("stage_times", {}).get("_build_knn_graph"),
            "t_score": info.get("stage_times", {}).get("get_anomaly_scores"),
            "P": (info.get("metrics") or {}).get("Precision"),
            "R": (info.get("metrics") or {}).get("Recall"),
            "F1": (info.get("metrics") or {}).get("F1-Score"),
            "AUC": (info.get("metrics") or {}).get("AUC"),
            "error": (info.get("error") or "")[:80],
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["dataset"] = pd.Categorical(df["dataset"], DS_ORDER, ordered=True)
        df = df.sort_values(["dataset", "algo", "n"])
    return df


def write_report(df):
    lines = ["# 大规模可扩展性基准测试 — 汇总报告\n",
             f"生成时间: 2026-08-19 (任务数 {len(df)})\n",
             "## 全量结果表\n",
             "| 算法 | 数据集 | N | 状态 | 精度 | 总耗时 | 训练耗时 | "
             "RSS峰值 | GPU峰值 | AUC | F1 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(
            f"| {r.algo} | {DS_NAMES[r.dataset]} | {r.n:,} | {r.status} "
            f"| {r.precision or '-'} | {fmt(r.elapsed_sec)} | {fmt(r.t_train)} "
            f"| {fmt_mb(r.rss_peak_mb)} | {fmt_mb(r.gpu_peak_mb)} "
            f"| {fmt_auc(r.AUC)} | {fmt_auc(r.F1)} |")
    ok = df[df.status == "OK"]
    lines += ["", "## 极限总览 (各算法×数据集的最大成功规模)\n",
              "| 算法 | 数据集 | 最大成功 N | 该规模耗时 | AUC | "
              "次大 N 的结果 |",
              "|---|---|---|---|---|---|"]
    for algo in ["GCN", "GCN-LOF", "NMIGOD"]:
        for ds in DS_ORDER:
            sub = ok[(ok.algo == algo) & (ok.dataset == ds)]
            if sub.empty:
                continue
            best = sub.loc[sub.n.idxmax()]
            larger = df[(df.algo == algo) & (df.dataset == ds) &
                        (df.n > best.n)]
            next_note = ("——" if larger.empty else
                         f"{larger.n.max():,} → {larger.loc[larger.n.idxmax()].status}")
            lines.append(
                f"| {algo} | {DS_NAMES[ds]} | {int(best.n):,} "
                f"| {fmt(best.elapsed_sec)} | {fmt_auc(best.AUC)} | {next_note} |")
    (RESULTS / "summary_report.md").write_text(
        "\n".join(lines), encoding="utf-8")
    print(f"[ok] 报告 → {RESULTS / 'summary_report.md'}")


def fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, (int, float)) and v >= 3600:
        return f"{v/3600:.1f}h"
    if isinstance(v, (int, float)) and v >= 60:
        return f"{v/60:.1f}min"
    return f"{v:.0f}s" if isinstance(v, (int, float)) else str(v)


def fmt_mb(v):
    return f"{v/1024:.2f}GB" if isinstance(v, (int, float)) and v == v else "-"


def fmt_auc(v):
    return f"{v:.4f}" if isinstance(v, (int, float)) and v == v else "-"


def direct_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                color=color, fontsize=8, va="center")


def plot_time_vs_n(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    # 左: KDDCup99 主曲线 (3 算法)
    ax = axes[0]
    sub = df[(df.dataset == "kddcup99") & (df.status == "OK")]
    for algo in ["GCN", "GCN-LOF", "NMIGOD"]:
        d = sub[sub.algo == algo].sort_values("n")
        ax.plot(d.n, d.elapsed_sec, marker="o", markersize=5,
                color=CAT[algo], label=algo)
        direct_label(ax, d.n.iloc[-1], d.elapsed_sec.iloc[-1], algo, CAT[algo])
    failed = df[(df.dataset == "kddcup99") & (df.status != "OK")]
    for _, r in failed.iterrows():
        ax.scatter([r.n], [r.elapsed_sec], marker="x", s=60, color="#d03b3b",
                   zorder=5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("数据规模 N"); ax.set_ylabel("总耗时 (s)")
    ax.set_title("KDDCup99: 运行时间 vs 规模 (×=达到极限)")
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="upper left")
    # 右: 全部数据集 (同一算法线风格按数据集)
    ax = axes[1]
    for i, ds in enumerate(DS_ORDER):
        d = df[(df.dataset == ds) & (df.status == "OK")]
        for algo in ["GCN", "GCN-LOF", "NMIGOD"]:
            dd = d[d.algo == algo].sort_values("n")
            if dd.empty:
                continue
            ax.plot(dd.n, dd.elapsed_sec, marker=".", markersize=4,
                    color=DS_COLORS[i], alpha=0.75,
                    linestyle="-" if algo == "GCN" else
                    "--" if algo == "GCN-LOF" else ":")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("数据规模 N"); ax.set_ylabel("总耗时 (s)")
    ax.set_title("全部数据集 (线型=算法, 颜色=数据集)")
    ax.grid(True, which="both", alpha=0.5)
    handles = [plt.Line2D([], [], color=c, lw=2, label=DS_NAMES[ds])
               for c, ds in zip(DS_COLORS, DS_ORDER)]
    handles += [plt.Line2D([], [], color="#52514e", lw=2, ls=ls, label=algo)
                for ls, algo in [("-", "GCN"), ("--", "GCN-LOF"), (":", "NMIGOD")]]
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "time_vs_n.png", dpi=150)
    plt.close(fig)
    print(f"[ok] 图 → {FIG_DIR / 'time_vs_n.png'}")


def plot_auc_vs_n(df):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True)
    for i, algo in enumerate(["GCN", "GCN-LOF", "NMIGOD"]):
        ax = axes[i]
        for j, ds in enumerate(DS_ORDER):
            d = df[(df.dataset == ds) & (df.algo == algo) &
                   (df.status == "OK")].sort_values("n")
            if d.empty:
                continue
            ax.plot(d.n, d.AUC, marker=".", markersize=4,
                    color=DS_COLORS[j], label=DS_NAMES[ds])
        ax.set_xscale("log")
        ax.set_xlabel("数据规模 N"); ax.set_ylabel("AUC")
        ax.set_title(algo)
        ax.grid(True, which="both", alpha=0.5)
        ax.set_ylim(0, 1.05)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "auc_vs_n.png", dpi=150)
    plt.close(fig)
    print(f"[ok] 图 → {FIG_DIR / 'auc_vs_n.png'}")


def plot_limit_overview(df):
    ok = df[df.status == "OK"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ypos = []
    labels = []
    colors = []
    y = 0
    for algo in ["GCN", "GCN-LOF", "NMIGOD"]:
        for ds in DS_ORDER:
            sub = ok[(ok.algo == algo) & (ok.dataset == ds)]
            if sub.empty:
                continue
            best = int(sub.n.max())
            full_n = df[df.dataset == ds].n.max()
            ypos.append(y)
            labels.append(f"{algo} · {DS_NAMES[ds]}")
            colors.append(CAT[algo])
            # 标记数据集的 full 规模 (灰线) 与失败点
            if best < full_n:
                ax.barh(y, full_n, height=0.5, color="#e1e0d9", zorder=1)
            ax.barh(y, best, height=0.5, color=CAT[algo], zorder=2)
            ax.text(best * 1.02, y, f"{best/1e6:.2f}M", va="center",
                    fontsize=8, color=INK2)
            y += 1
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("最大成功运行的数据规模 N (log)")
    ax.set_title("极限总览: 各算法×数据集最大可行规模 (灰条=数据集全量, "
                 "灰条比彩条长 = 未能跑全量)")
    ax.grid(True, axis="x", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "limit_overview.png", dpi=150)
    plt.close(fig)
    print(f"[ok] 图 → {FIG_DIR / 'limit_overview.png'}")


def main():
    df = load_df()
    if df.empty:
        print("无结果 (results/*/*/*/run_info.json), 先运行 run_all.py")
        return
    print(f"共 {len(df)} 个任务, OK {sum(df.status == 'OK')} 个")
    write_report(df)
    plot_time_vs_n(df)
    plot_auc_vs_n(df)
    plot_limit_overview(df)
    df.to_csv(RESULTS / "summary.csv", index=False, encoding="utf-8-sig")
    print(f"[ok] 汇总 CSV → {RESULTS / 'summary.csv'}")


if __name__ == "__main__":
    main()
