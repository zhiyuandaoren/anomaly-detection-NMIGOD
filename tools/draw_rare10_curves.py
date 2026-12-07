"""Reuse the checked 5x4 curve layout with only the six current methods."""
import draw_metric_curves_5x4 as figure
import numpy as np
from sklearn.metrics import precision_recall_curve

figure.INDEX = figure.ROOT / "results_rare10/curve_inputs.csv"
figure.OUT = figure.ROOT / "images/rare10_curves"
figure.AUDIT = figure.ROOT / "results_rare10/curve_sample_audit.csv"
figure.METHODS = ["NE-GCN", "GCN", "GCN-LOF", "NIEOD", "ADFNR", "DASOD"]
figure.SOURCE_METHODS = {m: m for m in figure.METHODS}
# Keep axis ticks and names readable at the manuscript's full text width.
# Reserve extra space between the enlarged tick labels and dataset labels.
figure.FONT_TICK = figure.font(60)
figure.FONT_PANEL = figure.font(70, True)
figure.FONT_LABEL = figure.font(72)
figure.FONT_LEGEND = figure.font(70)
figure.PLOT_Y1 = 550
figure.PLOT_X0 = 140
figure.PLOT_X1 = figure.PANEL_W - 75
figure.HEIGHT = 3500
figure.LEGEND_Y = figure.HEIGHT - 135

_base_curves = figure.curves_for_run


def curves_for_run(scores, y):
    result = _base_curves(scores, y)
    precision, recall, _ = precision_recall_curve(y, scores)
    # Include every score threshold and the all-positive endpoint. At recall=1,
    # this preserves the prevalence endpoint instead of choosing the first
    # threshold that happens to retrieve all positives.
    result["pr"] = np.interp(figure.GRID, recall[::-1], precision[::-1])
    result["pr"][0] = 1.0
    return result


figure.curves_for_run = curves_for_run

if __name__ == "__main__":
    figure.main()
