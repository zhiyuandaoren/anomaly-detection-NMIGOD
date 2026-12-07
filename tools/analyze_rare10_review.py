"""Summarize labels, selection variability, and supplemental runs."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from run_multiseed import DATASETS, FILE_MAP, SEEDS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results_rare10/review_supplement"
VARIANTS=["original","retain025","retain050","retain075","entropy_gate","multiscale","multiscale_retain050"]
METRICS=["F1_at_B","AUC","AP"]


def write(name,rows):
    if not rows:return
    OUT.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)


def interval_effect(difference,seed):
    rng=np.random.default_rng(seed)
    n,s=difference.shape
    # Paired dataset resampling, then paired split resampling within datasets.
    d=rng.integers(n,size=(20000,n))
    k=rng.integers(s,size=(20000,n,s))
    boot=difference[d[:,:,None],k].mean(axis=(1,2))
    lo,hi=np.quantile(boot,[.025,.975])
    mean=difference.mean(axis=1)
    wins=int((mean>1e-12).sum());losses=int((mean< -1e-12).sum())
    return {"difference":float(mean.mean()),"hierarchical_low":float(lo),"hierarchical_high":float(hi),
            "wins":wins,"ties":n-wins-losses,"losses":losses,
            "sign_p_unadjusted":float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.}


def main():
    label_rows=[]; candidate_rows=[]; choices=[]; label_summary=[]
    for ds in DATASETS:
        frame=pd.read_csv(ROOT/"datasets_rare10"/FILE_MAP.get(ds,ds+".csv"))
        y=frame["class"].eq("anomaly").to_numpy(dtype=int)
        num=frame.drop(columns="class").select_dtypes(include="number").shape[1]
        kind="Numerical" if num==frame.shape[1]-1 else "Categorical" if num==0 else "Mixed"
        vals={v:[] for v in VARIANTS}; counts=Counter()
        for seed in SEEDS:
            folder=ROOT/"results_rare10/selection"/f"seed{seed}"/ds
            audit=json.loads((folder/"selection.json").read_text())
            labeled=np.array(audit["outer_labeled_indices"])
            selected=audit["selected_variant"];counts[selected]+=1
            choices.append({"dataset":ds,"seed":seed,"type":kind,"objects":len(y),
                            "labeled_anomalies":int(y[labeled].sum()),"selected_variant":selected})
            folds=audit["candidates"]["original"]["folds"]
            for fold,f in enumerate(folds,1):
                tr=np.array(f["train"]);va=np.array(f["validation"])
                assert set(tr)|set(va)==set(labeled) and not set(tr)&set(va)
                label_rows.append({"dataset":ds,"seed":seed,"inner_fold":fold,
                    "outer_labeled_normal":int((y[labeled]==0).sum()),"outer_labeled_anomaly":int(y[labeled].sum()),
                    "inner_train_normal":int((y[tr]==0).sum()),"inner_train_anomaly":int(y[tr].sum()),
                    "inner_validation_normal":int((y[va]==0).sum()),"inner_validation_anomaly":int(y[va].sum())})
            for v in VARIANTS:
                r=audit["candidates"][v]
                assert r["folds"]==folds
                vals[v].append(r["validation_AP"])
        records=[r for r in label_rows if r["dataset"]==ds]
        label_summary.append({"dataset":ds,**{f+suffix:op(r[f] for r in records)
                 for f in records[0] if f not in ["dataset","seed","inner_fold"]
                 for suffix,op in [("_min",min),("_max",max)]}})
        for v in VARIANTS:
            candidate_rows.append({"dataset":ds,"variant":v,"outer_splits":5,
                "mean_inner_AP":float(np.mean(vals[v])),"std_across_outer_inner_AP":float(np.std(vals[v],ddof=1)),
                "selected_count":counts[v],"type":kind})
    write("label_counts_per_fold.csv",label_rows);write("label_count_ranges.csv",label_summary)
    write("candidate_validation_summary.csv",candidate_rows);write("selection_by_dataset.csv",choices)
    group_counts=[]
    for kind in ["Mixed","Numerical","Categorical"]:
        for v in VARIANTS:
            group_counts.append({"type":kind,"variant":v,"selected_count":sum(r["type"]==kind and r["selected_variant"]==v for r in choices)})
    write("selection_by_attribute_type.csv",group_counts)
    main_runs=pd.read_csv(ROOT/"results_rare10/main/per_run.csv")
    dispersion=[]
    for (method,ds),g in main_runs.groupby(["method","dataset"]):
        dispersion.append({"method":method,"dataset":ds,"splits":len(g),
            **{m+suffix:float(getattr(g[m],op)()) for m in METRICS for suffix,op in [("_mean","mean"),("_std","std")]}})
    write("main_metric_dispersion.csv",dispersion)
    comparisons=[]
    supplement_path=OUT/"per_run.csv"
    supp=pd.read_csv(supplement_path) if supplement_path.exists() else pd.DataFrame()
    if len(supp):
        write('supplement_metric_dispersion.csv',[
            {'variant':v,'dataset':ds,'splits':len(g),
             **{m+suffix:float(getattr(g[m],op)()) for m in METRICS for suffix,op in [('_mean','mean'),('_std','std')]}}
            for (v,ds),g in supp.groupby(['variant','dataset'])])
    comparator_frames={m:main_runs[main_runs.method.eq(m)] for m in ["NE-GCN-original","GCN","GCN-LOF"]}
    if len(supp):
        for v,g in supp.groupby("variant"):
            if len(g)==100:comparator_frames[v]=g
    target=main_runs[main_runs.method.eq("NE-GCN")].set_index(["dataset","seed"])
    for comparator,g in comparator_frames.items():
        other=g.set_index(["dataset","seed"])
        for metric in METRICS:
            diff=np.array([[target.loc[(ds,seed),metric]-other.loc[(ds,seed),metric] for seed in SEEDS] for ds in DATASETS])
            comparisons.append({"comparator":comparator,"metric":metric,**interval_effect(diff,20261105)})
    # Holm correction across all reported pairwise metric sign tests.
    order=np.argsort([r["sign_p_unadjusted"] for r in comparisons]);running=0.
    for rank,index in enumerate(order):
        running=max(running,min(1.,comparisons[index]["sign_p_unadjusted"]*(len(comparisons)-rank)))
        comparisons[index]["sign_p_Holm"]=running
    write("hierarchical_comparisons.csv",comparisons)
    write("analysis_scope.csv",[{"label_count_rows":len(label_rows),"candidate_summary_rows":len(candidate_rows),
        "bootstrap_replicates":20000,"bootstrap_seed":20261105,
        "scope":"descriptive paired dataset and split resampling; overlapping outer training sets; fixed prevalence draw"}])
    print(f"Wrote {len(label_rows)} fold-count rows, {len(candidate_rows)} candidate summaries, {len(comparisons)} paired effects")


if __name__=="__main__":main()
