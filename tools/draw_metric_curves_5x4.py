#!/usr/bin/env python3
"""Draw held-out, five-split mean F1, ROC, and PR curves for the paper."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "results_original_ratio" / "curve_inputs.csv"
OUT = ROOT / "images" / "metric_curves_5x4"
AUDIT = ROOT / "reports" / "metric_curve_sample_audit.csv"

METHODS = ["NE-GCN", "NE-GCN-focused", "GCN", "GCN-LOF", "ExtraTrees",
           "HistGradientBoosting", "NIEOD", "ADFNR", "DASOD"]
SOURCE_METHODS = {name: name for name in METHODS}
COLORS = {
    "NE-GCN": "#D62728",
    "GCN": "#2878B5",
    "GCN-LOF": "#2E8B57",
    "NIEOD": "#8064A2",
    "ADFNR": "#E68632",
    "DASOD": "#1B9E9A",
    "NE-GCN-focused": "#7F1D1D",
    "ExtraTrees": "#6B7280",
    "HistGradientBoosting": "#B8860B",
}
GRID = np.linspace(0.0, 1.0, 101)

# Canvas dimensions at 600 dpi; all three figures share an identical layout.
WIDTH, HEIGHT = 5100, 3770
LEFT, RIGHT, TOP = 190, 75, 55
COLS, ROWS = 5, 4
PANEL_W = (WIDTH - LEFT - RIGHT) // COLS
PANEL_H = 760
PLOT_X0, PLOT_X1 = 112, PANEL_W - 32
PLOT_Y0, PLOT_Y1 = 34, 574
ROW_GAP = 10
GRID_BOTTOM = TOP + ROWS * (PANEL_H + ROW_GAP)
LEGEND_Y = HEIGHT - 135


def font(size: int, bold: bool = False):
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


FONT_TICK = font(43)
FONT_PANEL = font(50, True)
FONT_LABEL = font(58)
FONT_LEGEND = font(50)


def read_inputs():
    index = pd.read_csv(INDEX)
    index = index[index["method"].isin(SOURCE_METHODS.values())].copy()
    datasets = sorted(index["dataset"].unique(), key=str.lower)
    seeds = sorted(index["seed"].unique(), key=int)
    if len(datasets) != 20 or len(seeds) != 5:
        raise ValueError(f"Expected 20 datasets and 5 seeds, found {len(datasets)} and {len(seeds)}")

    lookup = {}
    for row in index.to_dict("records"):
        key = (row["dataset"], int(row["seed"]), row["method"])
        if key in lookup:
            raise ValueError(f"Duplicate run index row: {key}")
        lookup[key] = row

    data = {}
    audit_rows = []
    for dataset in datasets:
        data[dataset] = {}
        for display_method, source_method in SOURCE_METHODS.items():
            run_curves = []
            for seed in seeds:
                own = lookup.get((dataset, int(seed), source_method))
                ref = lookup.get((dataset, int(seed), "NE-GCN"))
                if own is None or ref is None:
                    raise ValueError(f"Missing run for {dataset}, seed {seed}, method {source_method}")
                score_path = Path(own["score_file"])
                ref_path = Path(ref["score_file"])
                if not score_path.exists() or not ref_path.exists():
                    raise FileNotFoundError(score_path if not score_path.exists() else ref_path)

                ref_df = pd.read_csv(ref_path, usecols=["Original_Index", "True_Label", "Split"])
                held = ref_df[ref_df["Split"].eq("unlabeled")][["Original_Index", "True_Label"]]
                if held["Original_Index"].duplicated().any():
                    raise ValueError(f"Duplicate held-out indices in {ref_path}")
                scored = pd.read_csv(score_path, usecols=["Original_Index", "Anomaly_Score"])
                if scored["Original_Index"].duplicated().any():
                    raise ValueError(f"Duplicate scored indices in {score_path}")
                aligned = held.merge(scored, on="Original_Index", how="left", validate="one_to_one")
                if aligned["Anomaly_Score"].isna().any():
                    raise ValueError(f"Missing scores for {dataset}/{seed}/{display_method}")
                y = (aligned["True_Label"].to_numpy(dtype=float) > 0).astype(np.int64)
                scores = aligned["Anomaly_Score"].to_numpy(dtype=float)
                if np.unique(y).size != 2:
                    raise ValueError(f"Held-out labels lack a class for {dataset}/{seed}")
                run_curves.append(curves_for_run(scores, y))
                audit_rows.append({
                    "dataset": dataset,
                    "method": display_method,
                    "seed": int(seed),
                    "n_held_out": len(y),
                    "n_anomalies": int(y.sum()),
                    "score_file": str(score_path),
                })
            if len(run_curves) != len(seeds):
                raise AssertionError("Incomplete split coverage")
            data[dataset][display_method] = {
                key: np.mean([curve[key] for curve in run_curves], axis=0)
                for key in ("f1", "roc", "pr")
            }

    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit_rows).to_csv(AUDIT, index=False)
    return datasets, data


def curves_for_run(scores, y):
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    ys = y[order]
    n, positives = len(y), int(y.sum())
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)

    # F1 at each inspection budget; x is the fraction of held-out objects reviewed.
    budget_grid = np.arange(n + 1, dtype=float) / n
    precision = np.divide(tp, np.arange(1, n + 1), out=np.zeros(n), where=np.arange(1, n + 1) > 0)
    recall = tp / positives
    f1_rank = np.divide(2 * precision * recall, precision + recall,
                        out=np.zeros(n), where=(precision + recall) > 0)
    f1_curve = np.concatenate(([0.0], f1_rank))
    f1 = np.interp(GRID, budget_grid, f1_curve)

    # Collapse tied scores into thresholds so ties do not depend on row order.
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), n - 1]
    tps, fps = tp[ends], fp[ends]
    tpr, fpr = tps / positives, fps / (n - positives)
    tpr = np.r_[0.0, tpr]
    fpr = np.r_[0.0, fpr]
    if tpr[-1] != 1.0 or fpr[-1] != 1.0:
        tpr, fpr = np.r_[tpr, 1.0], np.r_[fpr, 1.0]
    roc = np.interp(GRID, fpr, tpr)

    pr_precision = tps / (tps + fps)
    pr_recall = tps / positives
    # Use the precision at the first threshold reaching each target recall.
    pr = np.empty_like(GRID)
    pr[0] = 1.0
    for i, target in enumerate(GRID[1:], start=1):
        j = min(np.searchsorted(pr_recall, target, side="left"), len(pr_recall) - 1)
        pr[i] = pr_precision[j]
    return {"f1": f1, "roc": roc, "pr": pr}


def draw_figure(datasets, data, metric, filename, xlabel, ylabel):
    im = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(im)
    panel_labels = [f"({chr(ord('a') + i)}) {name}" for i, name in enumerate(datasets)]

    for idx, dataset in enumerate(datasets):
        row, col = divmod(idx, COLS)
        ox = LEFT + col * PANEL_W
        oy = TOP + row * (PANEL_H + ROW_GAP)
        x0, x1 = ox + PLOT_X0, ox + PLOT_X1
        y0, y1 = oy + PLOT_Y0, oy + PLOT_Y1

        # Light grid and axes.
        for tick in (0.0, 0.5, 1.0):
            gx = x0 + int(tick * (x1 - x0))
            gy = y1 - int(tick * (y1 - y0))
            draw.line((gx, y0, gx, y1), fill="#E4E7EB", width=2)
            draw.line((x0, gy, x1, gy), fill="#E4E7EB", width=2)
            tx = f"{tick:.1f}"
            bounds = draw.textbbox((0, 0), tx, font=FONT_TICK)
            draw.text((gx - (bounds[2] - bounds[0]) / 2, y1 + 10), tx, fill="#333333", font=FONT_TICK)
            draw.text((ox + 4, gy - (bounds[3] - bounds[1]) / 2 - 2), tx, fill="#333333", font=FONT_TICK)
        draw.line((x0, y1, x1, y1), fill="#20252B", width=4)
        draw.line((x0, y0, x0, y1), fill="#20252B", width=4)

        for method in METHODS:
            values = data[dataset][method][metric]
            points = []
            for x, y in zip(GRID, values):
                px = x0 + int(x * (x1 - x0))
                py = y1 - int(np.clip(y, 0, 1) * (y1 - y0))
                points.append((px, py))
            draw.line(points, fill=COLORS[method], width=7 if method == "NE-GCN" else 5, joint="curve")

        label = panel_labels[idx]
        bounds = draw.textbbox((0, 0), label, font=FONT_PANEL)
        label_w = bounds[2] - bounds[0]
        label_y = oy + 620
        draw.text((ox + (PANEL_W - label_w) / 2, label_y), label, fill="#171A1D", font=FONT_PANEL)

    # Shared axis labels and a single centered legend beneath all panels.
    xlabel_bounds = draw.textbbox((0, 0), xlabel, font=FONT_LABEL)
    draw.text(((WIDTH - (xlabel_bounds[2] - xlabel_bounds[0])) / 2, GRID_BOTTOM + 4), xlabel,
              fill="#171A1D", font=FONT_LABEL)
    ylabel_im = Image.new("RGBA", (600, 100), (255, 255, 255, 0))
    ylabel_draw = ImageDraw.Draw(ylabel_im)
    ylabel_draw.text((0, 0), ylabel, fill="#171A1D", font=FONT_LABEL)
    ylabel_im = ylabel_im.rotate(90, expand=True)
    im.paste(ylabel_im, (10, TOP + (ROWS * PANEL_H - ylabel_im.height) // 2), ylabel_im)

    legend_widths = []
    for method in METHODS:
        bounds = draw.textbbox((0, 0), method, font=FONT_LEGEND)
        legend_widths.append(80 + bounds[2] - bounds[0] + 68)
    x = (WIDTH - sum(legend_widths)) // 2
    for method, item_width in zip(METHODS, legend_widths):
        cy = LEGEND_Y + 27
        draw.line((x, cy, x + 58, cy), fill=COLORS[method], width=8 if method == "NE-GCN" else 6)
        draw.text((x + 74, LEGEND_Y), method, fill="#171A1D", font=FONT_LEGEND)
        x += item_width

    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / f"{filename}.png", dpi=(600, 600), optimize=True)


def main():
    datasets, data = read_inputs()
    draw_figure(datasets, data, "f1", "f1_inspection_fraction", "Inspection fraction", "F1")
    draw_figure(datasets, data, "roc", "roc", "False positive rate", "True positive rate")
    draw_figure(datasets, data, "pr", "precision_recall", "Recall", "Precision")
    print(f"Datasets: {len(datasets)}; methods: {len(METHODS)}; splits: 5")
    print(f"Saved figures to {OUT}")
    print(f"Saved sample audit to {AUDIT}")


if __name__ == "__main__":
    main()
