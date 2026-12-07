"""Evidence-backed reviewer supplement for the rare10 manuscript generator."""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / 'results_rare10/review_supplement'
METRICS = ['F1_at_B', 'AUC', 'AP']
NAMES = {
    'heom_unit_raw': 'HEOM, unit edges, zero descriptor',
    'heom_unit_entropy': 'HEOM + descriptor, unit edges',
    'heom_association_raw': 'HEOM + NSA, zero descriptor',
    'uniform_same_retained_graph': 'Unit weights on retained full graph',
    'zero_entropy_same_graph': 'Zero descriptor on retained full graph',
    'retain050': 'Full structure + fixed retention 0.5',
    'multiscale': 'Full structure + three scales',
    'GCN-budget-matched': 'GCN with matched fit count',
}


def review_sections(table, cells, escape, macro, datasets):
    parts = [r'''\subsection{Label scarcity and selection records}
Both classes occur in the labeled subset. Table~\ref{tab:review_labels} reports class counts and ranges over the five outer splits and their two inner folds. The archive provides all 200 fold-level count records. In the smallest tasks, one anomalous training example per inner fold makes candidate ranking particularly noisy. Unweighted cross-entropy is kept identical across graph methods to avoid introducing a method-specific imbalance intervention; its majority-class bias remains a limitation. This choice does not establish that unweighted training is optimal.
''']
    counts = pd.read_csv(OUT / 'label_count_ranges.csv').set_index('dataset')
    def span(row, field):
        a, b = int(row[field+'_min']), int(row[field+'_max'])
        return str(a) if a == b else f'{a}--{b}'
    rows = []
    for ds in datasets:
        r = counts.loc[ds]
        rows.append([escape(ds), span(r,'outer_labeled_normal'), span(r,'outer_labeled_anomaly'),
                     span(r,'inner_train_normal'), span(r,'inner_train_anomaly')])
    parts.append(table('Labeled normal/anomaly counts. Inner training and validation have the same count ranges because the two folds are reversed.',
        'tab:review_labels', ['Dataset','Outer normal','Outer anomaly','Inner normal','Inner anomaly'],rows,wide=True))
    validation = pd.read_csv(OUT / 'candidate_validation_summary.csv')
    choices = pd.read_csv(OUT / 'selection_by_attribute_type.csv')
    variants = ['original','retain025','retain050','retain075','entropy_gate','multiscale','multiscale_retain050']
    short = ['Base','Retention 0.25','Retention 0.50','Retention 0.75','Descriptor gate','Three scales','Three scales + retention']
    rows = []
    for v, name in zip(variants, short):
        g = validation[validation.variant.eq(v)]
        freq = [int(choices[(choices.variant.eq(v)) & choices.type.eq(kind)].selected_count.sum()) for kind in ['Numerical','Mixed','Categorical']]
        rows.append([name,f'{g.mean_inner_AP.mean():.4f}',*map(str,freq)])
    parts.append(table('Training-only validation summary. AP averages the two folds, then five splits and 20 datasets. Counts refer to numerical/mixed/categorical input representations.',
        'tab:review_selection', ['Candidate','Mean AP','Num.','Mixed','Cat.'],rows,wide=True))
    parts.append(r'''The archive reports each candidate's mean inner AP and its dispersion across the five outer-split means for every dataset. These are not estimates of the variance between individual inner folds: the original selection records preserved the two-fold mean but not separate fold scores. The existing five outer splits also change the labeled set; they are not repeated inner partitions of a fixed labeled set. Thus frequencies and dispersion describe observed selection variation without establishing inner-selection stability. For purely categorical data the three radius multipliers produce identical neighborhoods; the tie rule favors the earlier single-scale setting. Three-scale propagation is selected in seven runs, and its retained variant in none, limiting evidence for a multiscale benefit.
''')
    # Only a complete supplementary matrix may enter the manuscript.
    runs = pd.read_csv(OUT / 'per_run.csv')
    summary = pd.read_csv(OUT / 'dataset_summary.csv')
    assert len(runs) == 800 and len(summary) == 160
    assert summary.seeds.eq(5).all() and set(summary.dataset) == set(datasets)
    sm = {v: summary[summary.variant.eq(v)][METRICS].mean().to_dict() for v in NAMES}
    ablation = [v for v in NAMES if v != 'GCN-budget-matched']
    names = ['Original full structure'] + [NAMES[v] for v in ablation]
    vals = [macro['NE-GCN-original']] + [sm[v] for v in ablation]
    bold = {m:cells([r[m] for r in vals]) for m in METRICS}
    rows = [[name,*[bold[m][i] for m in METRICS]] for i,name in enumerate(names)]
    parts.append(r'''\subsection{Matched component and validation-budget controls}
The following supplementary protocol was specified in response to review after inspecting the original benchmark. It is a diagnostic analysis on the same tasks, not an independent confirmatory experiment. All 20 datasets and five fixed outer splits are included; no held-out label selects any new setting. The classifier, initialization seeds, epochs and optimizer remain fixed. A removed node descriptor is replaced by a zero column, preserving input width and parameter count.

The first three ablations rebuild HEOM candidates from the corresponding raw or augmented representation. Unit-edge variants retain all candidate edges, while NSA variants apply positive-edge filtering and the isolated-node fallback. Hence their difference combines association weighting and filtering. Two further controls keep the full retained topology fixed: one replaces its positive weights by one, and one zeros only the GCN descriptor column. These distinguish edge-weight magnitude and node-input effects on that fixed topology. Retention and multiscale variants are fixed settings without inner selection; they are not new candidates selected by test performance.
''')
    parts.append(table('Fixed component controls: one final fit per split, equal dataset/split weights and shared network settings. Bold marks the highest displayed mean in this diagnostic table; these means do not identify universal component effects.',
        'tab:review_ablation',['Configuration','F1','AUC','AUPRC'],rows,wide=True))
    full=macro['NE-GCN-original']
    parts.append('On the fixed retained topology, original NSA magnitudes minus unit weights change macro AP by '+
        f"${full['AP']-sm['uniform_same_retained_graph']['AP']:+.4f}$; the original descriptor column minus a zero column changes it by "+
        f"${full['AP']-sm['zero_entropy_same_graph']['AP']:+.4f}$. Relative to base propagation, fixed retention 0.5 and fixed three-scale propagation change macro AP by "+
        f"${sm['retain050']['AP']-full['AP']:+.4f}$ and ${sm['multiscale']['AP']-full['AP']:+.4f}$, respectively. "+
        'These are conditional average effects with matched initialization and topology where specified; they do not establish benefit on every dataset or independent confirmation of the proposed components.')
    parts.append(r'''The fit-count-matched GCN uses the original GCN representation and Euclidean one-hot candidate graph, with constant-retention candidates $\{0,0.125,0.25,0.375,0.5,0.625,0.75\}$. Its operator is $(1-r)S_{\mathrm{GCN}}+rI$. It uses exactly the same labeled-only two-fold split, fold initialization seeds, mean-AP selection, earlier-candidate tie rule, and final refitting protocol as NE-GCN: 14 inner fits plus one final fit. Thus it matches training-fit count and shared network settings, not graph-construction cost, search-family flexibility, or wall-clock time.
''')
    bm = sm['GCN-budget-matched']
    vals = [macro['GCN'], bm, macro['NE-GCN']]
    bold = {m:cells([r[m] for r in vals]) for m in METRICS}
    rows = [[name,*[bold[m][i] for m in METRICS]] for i,name in enumerate(['Fixed GCN','GCN with matched fit count','Validated NE-GCN'])]
    parts.append(table('GCN search-budget control (20 datasets, five matched splits). Bold compares these procedures only.',
        'tab:review_budget',['Procedure','F1','AUC','AUPRC'],rows,small=True,wide=False))
    native = pd.read_csv(OUT.parent / 'main/dataset_summary.csv').set_index(['method','dataset'])
    matched = summary[summary.variant.eq('GCN-budget-matched')].set_index('dataset')
    rows=[]
    for ds in datasets:
        pairs=[cells([native.loc[('NE-GCN',ds),m],matched.loc[ds,m]]) for m in METRICS]
        rows.append([escape(ds),*[value for pair in pairs for value in pair]])
    parts.append(table('Per-dataset validation-budget control (five-split means). Each metric compares NE-GCN (NE) with matched-fit-count GCN (GC); bold is within that pair, including displayed ties.',
        'tab:review_budget_datasets',['Dataset','F1 (NE)','F1 (GC)','AUC (NE)','AUC (GC)','AUPRC (NE)','AUPRC (GC)'],rows,wide=True))
    diff = [macro['NE-GCN'][m]-bm[m] for m in METRICS]
    parts.append('NE-GCN minus the fit-count-matched GCN has macro differences (F1, AUC, AP) of '+
        ', '.join(f'${d:+.4f}$' for d in diff)+'. This control must be considered alongside the original fixed-baseline comparison; extra validation fits alone are a plausible contributor to its original apparent advantage.')
    effects = pd.read_csv(OUT / 'hierarchical_comparisons.csv')
    rows=[]
    for comparator, name in [('NE-GCN-original','Fixed NE-GCN'),('GCN-budget-matched','Matched-budget GCN')]:
        for m, label in zip(METRICS,['F1','AUC','AP']):
            r=effects[(effects.comparator.eq(comparator)) & effects.metric.eq(m)].iloc[0]
            rows.append([name,label,f"${r.difference:+.4f}$",f"$[{r.hierarchical_low:+.4f},{r.hierarchical_high:+.4f}]$",
                f'{int(r.wins)}/{int(r.ties)}/{int(r.losses)}',('$<0.001$' if r.sign_p_Holm < .001 else f'{r.sign_p_Holm:.3f}')])
    parts.append(table('Paired descriptive effects, NE-GCN minus control. Hierarchical intervals resample datasets and paired outer splits (20,000 draws, seed 20261105). Sign-test adjustment uses Holm across all 33 archived comparator--metric tests.',
        'tab:review_uncertainty',['Control','Metric','Difference',r'95\% interval','W/T/L','Holm $p$'],rows,wide=True))
    parts.append(r'''The hierarchical intervals supplement the dataset-only intervals; the outer labeled sets overlap and the benchmark collection is selected. Neither interval is a population-generalization guarantee. Positive average differences, intervals, and dataset sign tests address different summaries. In particular, the original control's weak sign-test evidence does not justify a broad or component-wise superiority claim. Per-dataset means, standard deviations and all run scores are exported separately; standard deviations are omitted from manuscript tables for readability.
''')
    graph = pd.read_csv(OUT / 'graph_diagnostics.csv')
    graph = graph[graph.view.eq('entropy')].set_index('dataset')
    rows=[]
    for ds in datasets:
        r=graph.loc[ds]
        rows.append([escape(ds),f'{100*r.retained_directed_fraction_after_fallback:.1f}',f'{100*r.isolated_fraction_before_fallback:.1f}',
            str(int(r.connected_components)),f'{100*r.candidate_cross_class_share:.1f}',f'{100*r.retained_cross_class_share:.1f}',f'{100*r.weighted_cross_class_share:.1f}'])
    parts.append(r'''\subsection{Graph diagnostics and measured supplemental cost}
Table~\ref{tab:review_graph} audits the base augmented graph before self-loops. Retention is the fraction of directed candidate edges kept after positive filtering and isolated-node fallback; the archive also reports the initial positive fraction and fallback edge counts. Isolation is measured after symmetrizing positive edges and before fallback. Candidate cross-class shares use directed candidates; retained shares use final undirected edges. Labels enter these diagnostics retrospectively only, never graph construction or candidate selection. A lower weighted cross-class share can reflect downweighting rather than deletion, and does not prove that all removed edges were harmful.
''')
    parts.append(table('Base-graph diagnostics (percentages except component counts). Candidate/retained cross-class shares are unweighted; the final column weights retained edges by NSA. Raw-candidate diagnostics are also archived.',
        'tab:review_graph',['Dataset',r'Retained (\%)',r'Isolated (\%)','Components',r'Candidate cross (\%)',r'Retained cross (\%)',r'Weighted cross (\%)'],rows,wide=True))
    parts.append(f"Across these base graphs, directed retention after fallback ranges from {100*graph.retained_directed_fraction_after_fallback.min():.1f}\\% to {100*graph.retained_directed_fraction_after_fallback.max():.1f}\\%; pre-fallback isolation reaches {100*graph.isolated_fraction_before_fallback.max():.1f}\\%. "+
        f"Final component counts range from {int(graph.connected_components.min())} to {int(graph.connected_components.max())}. "+
        'Fallback prevents isolated vertices but does not guarantee a connected graph or class-pure components. These structural summaries are not sufficient to explain predictive performance without the matched component results.')
    if graph.positive_candidate_fraction.min()>.99 and graph.isolated_before_fallback.sum()==0:
        parts.append('In this collection, positive filtering preserves more than 99\\% of candidates in every augmented graph and no vertex requires fallback. Thus removal of nonpositive edges is not a supported primary explanation of the benchmark differences. The weighting-on-fixed-topology and descriptor controls are more informative about the operative mechanisms here; disconnected components can already arise from candidate neighborhoods.')
    stage=pd.read_csv(OUT / 'graph_stage_timings.csv')
    budget=runs[runs.variant.eq('GCN-budget-matched')].elapsed_seconds
    fixed=runs[(~runs.variant.eq('GCN-budget-matched')) & runs.elapsed_seconds.notna()].elapsed_seconds
    parts.append('The supplementary runs use CPU training with two PyTorch threads. Measured median times across the 20 prepared datasets are '+
        f"{stage.preprocessing_and_neighborhood_seconds.median():.3f} s for preprocessing plus base attribute neighborhoods, "+
        f"{stage.entropy_candidate_search_seconds.median():.3f} s for augmented candidate search, and {stage.entropy_association_seconds.median():.3f} s for base candidate association. "+
        f"The median observed fixed-ablation fit is {fixed.median():.3f} s; the matched-budget GCN's 15-fit total has median {budget.median():.3f} s. Fit timers include optimization and final scoring, but exclude model initialization. "+
        'Per-dataset stage times, per-run training times, environment details and exact-score reuse flags are archived. Nursery fixed ablations and three outer-split budget controls ran concurrently with the main runner; timings reflect shared system load. These measurements exclude cached original/multiscale construction and are not end-to-end NE-GCN runtime or a hardware-matched comparison with the original study. No peak-memory, GPU-memory, large-sample stage-time, or approximate-neighbor recall measurement is available.')
    return parts
