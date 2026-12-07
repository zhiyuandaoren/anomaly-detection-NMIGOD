"""Generate paper tables and claims exclusively from audited rare10 results."""
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from run_multiseed import DATASETS, FILE_MAP, SEEDS
from run_rare10_study import DATA, OUT, VARIANTS, write_csv
import run_large_size_sweep_20261126 as large_study
from rare10_review_sections import review_sections

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["NE-GCN", "GCN", "GCN-LOF", "NIEOD", "ADFNR", "DASOD"]
LABELS = {"F1_at_B": "F1", "AUC": "AUC", "AP": "AUPRC"}


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def escape(s):
    return str(s).replace("_", r"\_")


def pvalue(value):
    return "$<0.001$" if value < .001 else f"{value:.3f}"


def metric_cells(values):
    # Mark all ties at the displayed precision, without privileging a method.
    formatted = [f"{float(v):.4f}" for v in values]
    best = max(float(v) for v in formatted)
    return [r"\textbf{" + v + "}" if float(v) == best else v for v in formatted]


def result_rows(methods, metrics, index, names=None, label_access=False):
    """Bold each metric's best displayed mean across the compared methods."""
    cells = {metric: metric_cells([index[m][metric] for m in methods]) for metric in metrics}
    return [[(names or {}).get(m, m),
             *(["20\\%" if m in METHODS[:3] else "None"] if label_access else []),
             *[cells[metric][i] for metric in metrics]] for i, m in enumerate(methods)]


def table(caption, label, headers, rows, columns=None, small=True, wide=True):
    environment = "table*" if wide else "table"
    return ("\\begin{" + environment + "}[!tbp]\n\\centering\n\\renewcommand{\\arraystretch}{0.96}\n" +
            ("\\scriptsize\n\\setlength{\\tabcolsep}{4pt}\n" if small else "") +
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n" +
            "\\begin{tabular}{" + (columns or "l" + "c" * (len(headers) - 1)) + "}\n\\toprule\n" +
            " & ".join(headers) + r" \\" + "\n\\midrule\n" +
            "\n".join(" & ".join(str(v) for v in row) + r" \\" for row in rows) +
            "\n\\bottomrule\n\\end{tabular}\n\\end{" + environment + "}\n")


def paired(index, comparator):
    rng = np.random.default_rng(20261104)
    rows = []
    for metric in LABELS:
        diff = np.array([float(index[("NE-GCN", d)][metric]) - float(index[(comparator, d)][metric]) for d in DATASETS])
        boot = diff[rng.integers(0, len(diff), size=(20000, len(diff)))].mean(axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        wins, losses = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
        rows.append({"comparator": comparator, "metric": metric,
                     "difference": float(diff.mean()), "low": float(lo), "high": float(hi),
                     "wins": wins, "losses": losses, "ties": len(diff) - wins - losses,
                     "p_sign_unadjusted": float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0})
    return rows


def curve_index():
    curve_rows = []
    for ds in DATASETS:
        for seed in SEEDS:
            for method in METHODS:
                score_file = (OUT / "unsupervised" / method / "one_run" / ds / "detection_results.csv"
                              if method in METHODS[3:] else OUT / "main" / method / f"seed{seed}" / ds / "scores.csv")
                curve_rows.append({"dataset": ds, "seed": seed, "method": method, "score_file": str(score_file)})
    write_csv(OUT / "curve_inputs.csv", curve_rows, ["dataset", "seed", "method", "score_file"])


def build(main_only=False):
    ds_rows = read(OUT / "main/dataset_summary.csv")
    index = {(r["method"], r["dataset"]): r for r in ds_rows}
    for method in METHODS + ["NE-GCN-original"]:
        for ds in DATASETS:
            assert int(index[(method, ds)]["seeds"]) == 5
    manifest = read(DATA / "manifest.csv")
    main_runs = read(OUT / "main/per_run.csv")
    macro = {m: {metric: statistics.mean(float(index[(m, d)][metric]) for d in DATASETS)
                 for metric in LABELS} for m in METHODS + ["NE-GCN-original"]}
    differences = [r for comparator in ("NE-GCN-original", "GCN", "GCN-LOF") for r in paired(index, comparator)]
    write_csv(OUT / "paired_comparisons.csv", differences, list(differences[0]))
    parts = [r"""\subsection{Controlled rare-anomaly datasets}
The NE\_GCN implementation and benchmark inputs accompany the reproduction instructions. The experiment scripts generate per-run scores and metrics, label counts, selection records, and graph diagnostics.

We construct 20 controlled binary anomaly tasks from the archived input snapshots. The existing \texttt{normal}/\texttt{anomaly} mapping is fixed. All normal objects are retained. If $n_+$ anomalous and $n_-$ normal objects are available, the number of retained anomalies is $\min(n_+,\lfloor n_-/9\rfloor)$, selected uniformly without replacement with a fixed, dataset-specific seed derived from 20261104. Thus each positive fraction is at most 10\%; already rarer tasks retain their objects. The procedure is fixed before model training and never uses detector scores to choose samples. Original files, retained source-row indices, and SHA-256 manifests accompany the results. Table~\ref{tab:dataset} describes the actual sampled inputs.

This is a controlled prevalence intervention, not evidence that these are the natural anomaly rates of the source populations. Reducing the positive fraction makes the designated anomalies rare but does not by itself establish their semantic abnormality. Some source-level multiclass mappings remain unavailable. Every method receives the same prepared sample; new results are not numerically compared with earlier experiments at different prevalences.
"""]
    rows = []
    dataset_configs = []
    for i, row in enumerate(manifest, 1):
        frame = pd.read_csv(DATA / row["file"]).drop(columns="class")
        num = frame.select_dtypes(include="number").shape[1]
        kind = "Mixed" if 0 < num < frame.shape[1] else "Numerical" if num == frame.shape[1] else "Categorical"
        rows.append([i, escape(row["dataset"]), row["objects"], row["attributes"],
                     row["anomalies"], f"{100*float(row['anomaly_ratio']):.2f}", kind])
        dataset_configs.append({"No.": i, "Dataset": row["dataset"], "File": row["file"],
                                "Objects": row["objects"], "Attributes": row["attributes"],
                                "Outliers": row["anomalies"], "OutlierRatio": 100*float(row["anomaly_ratio"]),
                                "DataType": kind, "OutlierLabel": "class", "OutlierValues": "anomaly"})
    write_csv(DATA / "datasets_config.csv", dataset_configs, list(dataset_configs[0]))
    parts.append(table("Prepared rare-anomaly tasks. All normals are retained; anomalous objects are randomly subsampled only when their fraction exceeds 10\\%. Parsed type describes the CSV representation.",
                       "tab:dataset", ["No.", "Dataset", "Objects", "Attributes", "Anomalies", "Anomaly (\\%)", "Parsed type"], rows,
                       columns="rlrrrrl"))
    parts.append(r"""\subsection{Matched evaluation and training-only design selection}
We use five stratified 20\% labeled/80\% held-out splits with seeds 42, 7, 123, 2024, and 31. The split and object identities are shared by all methods. Evaluation is transductive: all feature vectors may be used for label-free preprocessing and graph construction; held-out labels are masked during fitting and model selection. GCN, GCN-LOF, and NE-GCN use two graph-convolution layers with one 128-unit hidden layer, 200 epochs, dropout 0.5, learning rate 0.01, Adam weight decay $5\times10^{-4}$, and $k=10$. Their feature construction and propagation operators are method-specific. NE-GCN and GCN use a two-logit softmax; GCN-LOF uses its scalar anomaly logit and sigmoid, with ten LOF neighbors. The masked, unweighted binary cross-entropy objective is equivalent under these output parameterizations. No evaluation-label score reversal is applied.

For NE-GCN, the propagation design is selected independently within each dataset and outer split. The labeled 20\% is divided into two stratified folds. Each candidate is trained for 200 epochs on one fold and scored on the other, then the folds are reversed. Selection maximizes mean fold average precision, with exact ties resolved in favor of the simpler, earlier-listed configuration. The seven prespecified candidates are single-scale propagation with retention $0$, $0.25$, $0.50$, or $0.75$; entropy-conditioned retention $r_i=0.5e_i$; three-scale propagation without retention; and three-scale propagation with retention $0.5$. Their order is the tie-break order. The selected candidate is then refit on all labeled objects. The reference control uses the original single-scale operator without this selection. All candidates share node features, hidden width, optimizer, epochs, and initialization seeds. Two-fold selection costs 14 training fits plus the final fit per outer split. The fixed comparison methods have no corresponding propagation search, so this is a comparison of the complete validated procedure, not a claim that its gain is caused by a single component or by equal search budgets.

NIEOD, ADFNR, and DASOD compute scores without fitting labels and are evaluated on the identical held-out objects. NIEOD represents neighborhood-entropy scoring, ADFNR represents fuzzy-neighborhood rough-set scoring, and DASOD represents concept-based scoring. These distinct structural assumptions make them useful contextual references; their label access differs from the semi-supervised graph methods. Hyperparameters follow the existing paper-aligned implementations: NIEOD $\lambda=0.5$, ADFNR $\epsilon=0.5$, and DASOD $\lambda=0.05$ with $K=3$, 6, or 8 for the prespecified categorical, mixed, and numerical dataset groups. They are not tuned using held-out labels.

\subsection{Metrics}
We report ROC AUC, average precision (AP, labeled AUPRC in the tables), and F1. For F1, the inspection budget is $B=\lceil(n_{+,L}/n_L)n_E\rceil$, where $n_L$ is the labeled-set size, $n_{+,L}$ is its anomaly count, and $n_E$ is the held-out-set size. Thus the decision rule uses only the labeled anomaly fraction: the highest-scoring $B$ held-out objects are predicted anomalous. The same rule applies to all methods. Exact score ties at the budget boundary use the preserved source-row order. This budget is not a fixed top-10\% rule. In small tasks, rounding and prevalence estimation can make $B$ differ from the actual held-out anomaly count, so even a perfect ranking need not achieve unit F1. AUC and AP use held-out labels after fitting. AP is the stepwise average-precision statistic rather than trapezoidal PR area. Each table cell averages the five splits; macro means weight the 20 dataset means equally. Tables display means without standard deviations; all split records are retained. Dataset-paired bootstrap intervals use 20,000 resamples with seed 20261104, and unadjusted sign tests are descriptive for this selected collection.

\subsection{Main results}
""")
    parts.append(table("Semi-supervised macro held-out results on 20 rare-anomaly tasks. Bold marks the best displayed mean within this label-access group, including ties.",
                       "tab:rare_macro", ["Method", "Training labels", "F1", "AUC", "AUPRC"],
                       result_rows(METHODS[:3], LABELS, macro, label_access=True), small=True, wide=False))
    parts.append(table("Unsupervised structural references on the identical held-out objects. Scoring uses no labels; the common F1 decision budget uses labeled prevalence. Bold compares only this group.",
                       "tab:rare_macro_unsup", ["Method", "F1", "AUC", "AUPRC"],
                       result_rows(METHODS[3:], LABELS, macro), small=False, wide=False))
    leading = [LABELS[x] for x in LABELS if macro["NE-GCN"][x] >= max(macro[m][x] for m in METHODS[:3]) - 1e-12]
    if leading:
        parts.append("The original semi-supervised comparison yields positive macro differences for NE-GCN, but the fixed baselines do not have its search budget. The matched-budget control below is therefore necessary before attributing these differences to structural representation.")
    for comparator, name in (("NE-GCN-original", "the fixed single-scale control"), ("GCN", "GCN")):
        diffs = [r for r in differences if r["comparator"] == comparator]
        parts.append("Relative to " + name + ", NE-GCN's macro differences (F1, AUC, AP) are " +
                     ", ".join(f"{r['difference']:+.4f}" for r in diffs) + ". The corresponding dataset-bootstrap 95\\% intervals are " +
                     ", ".join(f"$[{r['low']:+.4f}, {r['high']:+.4f}]$" for r in diffs) +
                     ". Dataset win/tie/loss counts are " + ", ".join(f"{r['wins']}/{r['ties']}/{r['losses']}" for r in diffs) +
                     "; unadjusted sign-test $p$-values are " + ", ".join(pvalue(r['p_sign_unadjusted']) for r in diffs) + ".")
    parts.append("These averages do not establish that NE-GCN is best on every dataset. Changes in prevalence alter the task and the AP baseline, so only methods evaluated on these identical prepared samples are compared here.")
    ap_delta = sorted([(float(index[("NE-GCN", d)]["AP"]) - float(index[("NE-GCN-original", d)]["AP"]), d) for d in DATASETS])
    largest_gains = [v for v in reversed(ap_delta) if v[0] > 1e-12][:3]
    largest_losses = [v for v in ap_delta if v[0] < -1e-12][:3]
    if largest_gains:
        parts.append("The largest dataset-mean AP gains over fixed propagation occur on " +
                     ", ".join(escape(d) + f" ({delta:+.4f})" for delta, d in largest_gains) + ".")
    if largest_losses:
        parts.append("The largest AP regressions occur on " +
                     ", ".join(escape(d) + f" ({delta:+.4f})" for delta, d in largest_losses) +
                     ". Training-only validation can select an inferior operator, especially with very few labeled anomalies; self-retention is not uniformly beneficial.")
    for metric, header in LABELS.items():
        for group, suffix, description in [(METHODS[:3], "", "Semi-supervised"), (METHODS[3:], "_unsup", "Unsupervised structural")]:
            parts.append(table(f"{description} per-dataset {header} (five-split means). Bold compares only the methods in this table, including ties.", "tab:rare_" + metric.lower() + suffix,
                               ["Dataset"] + group,
                               [[escape(ds), *metric_cells([index[(m, ds)][metric] for m in group])] for ds in DATASETS], wide=False))
    parts.append(r"\subsection{Propagation control and design choices}")
    parts.append(table("Controlled comparison using the same rare inputs, outer splits, encoded input width, GCN weights at initialization, and training settings. The selected procedure includes training-only validation; the fixed control has a single operator. Bold marks the best displayed mean in each metric, including ties.",
                       "tab:rare_control", ["Configuration", "F1", "AUC", "AUPRC"],
                       result_rows(["NE-GCN-original", "NE-GCN"], LABELS, macro,
                                   {"NE-GCN-original": "Fixed single-scale NE-GCN", "NE-GCN": "NE-GCN with validated propagation"}), small=False))
    counts = Counter(r["selected_variant"] for r in main_runs if r["method"] == "NE-GCN")
    parts.append("Across the 100 outer runs, training-only validation selected " +
                 ", ".join(escape(v) + f" in {counts[v]} runs" for v in VARIANTS) +
                 ". The fixed control isolates the overall selection procedure relative to its original operator; it does not independently identify each gate or scale's causal contribution. Small datasets have very few labeled anomalies, making inner selection noisy.")
    parts.extend(review_sections(table, metric_cells, escape, macro, DATASETS))
    parts.append(r"""\subsection{Held-out curves}
Figures~\ref{fig:rare_f1}--\ref{fig:rare_pr} show the held-out five-split mean curves for the six original comparison procedures. The review-driven controls are reported separately in the component and budget tables. Each figure has five columns and four rows; dataset names appear beneath alphabetically numbered panels. The red curve denotes NE-GCN. F1 curves vary the inspection fraction for descriptive visualization only; their maxima do not select the budget used in the result tables.
""")
    for name, caption, label in [("f1_inspection_fraction", "F1 versus held-out inspection fraction on the prepared rare-anomaly datasets.", "f1"),
                                  ("roc", "ROC curves on the prepared rare-anomaly datasets.", "roc"),
                                  ("precision_recall", "Precision--recall curves on the prepared rare-anomaly datasets.", "pr")]:
        parts.append("\\begin{figure*}[!t]\n\\centering\n\\includegraphics[width=\\textwidth]{images/rare10_curves/" + name + ".png}\n" +
                     f"\\caption{{{caption} Red represents NE-GCN; each curve averages five matched held-out splits.}}\n\\label{{fig:rare_{label}}}\n\\end{{figure*}}")
    if main_only:
        (OUT / "main_experiments_preview.tex").write_text("\n\n".join(parts), encoding="utf-8")
        curve_index()
        print(json.dumps({"macro": macro, "selected_counts": dict(counts)}, indent=2))
        return
    large_runs = read(large_study.OUT / "per_run.csv")
    by_large = {}
    large_config_rows = []
    large_table_rows = []
    for ds, size in large_study.SAMPLE_SIZES.items():
        dataset_rows = [r for r in large_runs if r["dataset"] == ds and int(r["size"]) == size]
        name = escape(large_study.DATA_LABELS[ds])
        anomaly_counts = {int(r["n_anomalies"]) for r in dataset_rows}
        if len(anomaly_counts) != 1:
            raise ValueError(f"Missing or inconsistent large sample: {ds}")
        anomalies = anomaly_counts.pop()
        large_config_rows.append([name, f"{size:,}", f"{anomalies:,}", f"{100 * anomalies / size:.2f}"])
        means = {}
        for method in large_study.METHODS:
            runs = [r for r in dataset_rows if r["method"] == method]
            if sorted(int(r["seed"]) for r in runs) != sorted(large_study.SEEDS):
                raise ValueError(f"Incomplete large comparison: {ds}, {method}")
            means[method] = {metric: statistics.mean(float(r[label]) for r in runs)
                             for metric, label in LABELS.items()}
        by_large[ds] = means
        large_table_rows.extend([[name, *row] for row in result_rows(large_study.METHODS, LABELS, means)])
    parts.append(r"""\subsection{Large-sample semi-supervised comparison}
The five large datasets are sampled at fixed sizes with stratified sampling capped at 10\% anomalies. NE-GCN uses single-scale propagation with 0.75 self-feature retention, selected from the small-task validation results. The three semi-supervised methods use matched splits with seeds 42, 7, and 123.
""")
    parts.append(table("Prepared large samples.", "tab:rare_large_config",
                       ["Dataset", "Objects", "Anomalies", "Anomaly (\\%)"],
                       large_config_rows, small=False, wide=False))
    parts.append(table("Held-out large-sample performance (three matched split means). Bold marks the best displayed mean per dataset and metric, including ties.",
                       "tab:rare_large", ["Dataset", "Method", "F1", "AUC", "AUPRC"],
                       large_table_rows, small=True, wide=False))
    large_delta = {metric: statistics.mean(means["NE-GCN"][metric] - means["GCN"][metric]
                                          for means in by_large.values())
                   for metric in LABELS}
    parts.append("The macro differences from GCN over the five large datasets (F1, AUC, AP) are " +
                 ", ".join(f"{large_delta[metric]:+.4f}" for metric in LABELS) + ".")
    parts.append(r"""\subsection{Limitations}
The prevalence cap creates controlled tasks by deleting positives; it does not recover natural event frequencies or verify unavailable source label mappings. A single fixed sampling draw per dataset is used, followed by repeated label splits rather than repeated anomaly subsampling. Neither repeated prevalence draws nor repeated inner partitions of a fixed labeled set are evaluated. Some small tasks have only two or three labeled anomalies, which limits validation stability. The procedure is transductive and needs labeled examples of both classes. Additional inner fits increase selection cost. The supplemental GCN control matches fit count, but representations, output heads, search families and total graph costs still differ across methods. Gate-coefficient sensitivity, HVDM candidates, peak memory and large-input approximate-neighbor recall remain untested. No general advantage over conventional supervised tabular models is established. Sparse candidate search for mixed large inputs can miss global HEOM neighbors; neither these samples nor the descriptive bootstrap intervals establish population generalization or full-source scalability. Dynamic graph learning, heterogeneous attribute-value graphs, and contrastive objectives require separate controlled studies before any performance claims.
""")
    (OUT / "main_experiments.tex").write_text("\n\n".join(parts), encoding="utf-8")
    # Curve inputs preserve the same held-out identities across all six methods.
    curve_index()
    print(json.dumps({"macro": macro, "selected_counts": dict(counts)}, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-only", action="store_true", help="Write a separate preview while large runs finish")
    args = parser.parse_args()
    build(args.main_only)
