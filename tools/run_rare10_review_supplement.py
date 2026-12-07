"""Review-driven, matched ablations and a fit-count-matched GCN control.

The original model and held-out split records are frozen. This supplemental
analysis was designed after reviewing the original benchmark results; it is
not an independent confirmation study. No held-out label selects a setting.
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from run_multiseed import DATASETS, SEEDS, GCN_KW
from run_rare10_study import (load_module, prepare_graphs, source, split, metrics,
                              sparse_blend, write_csv, VARIANTS)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results_rare10/review_supplement"
PROTOCOL="rare10_review_v1"
ALPHAS=[0.,.125,.25,.375,.5,.625,.75]
FIXED=["heom_unit_raw","heom_unit_entropy","heom_association_raw",
       "uniform_same_retained_graph","zero_entropy_same_graph",
       "retain050","multiscale"]
NE_CLASS=load_module("NE-GCN").GCNClassifier
GC_CLASS=load_module("GCN").GCNClassifier


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2),encoding="utf-8")


def fit(content,graph,train,seed,classifier=NE_CLASS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model=classifier(content["x"].shape[1],hidden1=128,hidden2=128,dropout=.5)
    optimizer=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=5e-4)
    target=torch.as_tensor(content["y"][train],dtype=torch.long)
    start=time.perf_counter()
    for _ in range(200):
        model.train(); optimizer.zero_grad()
        logits,_=model(content["x"],graph)
        loss=torch.nn.functional.cross_entropy(logits[train],target)
        loss.backward(); optimizer.step()
    model.eval()
    with torch.no_grad():
        logits,_=model(content["x"],graph)
        score=torch.softmax(logits,dim=1)[:,1].numpy().astype(float)
    return score,time.perf_counter()-start


def make_model(ds):
    model=load_module("NE-GCN").AnomalyDetectionFramework(random_state=42,**GCN_KW)
    model.df_raw=pd.read_csv(source(ds)); model.target_column="class"
    model.anomaly_values=["anomaly"]; model.preprocess_data()
    model._compute_attribute_statistics()
    return model


def graph_stats(ii,jj,weight,y,ds,view):
    keep=weight>0
    pos=sparse.coo_matrix((np.ones(int(keep.sum())),(ii[keep],jj[keep])),shape=(len(y),len(y))).tocsr()
    pos=pos.maximum(pos.T)
    isolated=int(np.sum(np.asarray(pos.sum(axis=1)).ravel()==0))
    # Mirror the implementation's fallback for initially isolated vertices.
    has=np.zeros(len(y),bool); has[ii[keep]]=True; has[jj[keep]]=True
    iso=np.flatnonzero(~has)
    i2,j2,w2=ii[keep],jj[keep],weight[keep]
    if len(iso):
        choices=np.flatnonzero(np.isin(ii,iso))
        order=choices[np.lexsort((-weight[choices],ii[choices]))]
        selected=order[np.unique(ii[order],return_index=True)[1]]
        i2=np.r_[i2,ii[selected]]; j2=np.r_[j2,jj[selected]]
        w2=np.r_[w2,np.maximum(weight[selected],1e-3)]
    final=sparse.coo_matrix((w2,(i2,j2)),shape=(len(y),len(y))).tocsr()
    final=final.maximum(final.T)
    upper=sparse.triu(final,k=1).tocoo()
    same=y[upper.row]==y[upper.col]
    candidate_same=y[ii]==y[jj]
    return {"dataset":ds,"view":view,"objects":len(y),"candidate_directed_edges":len(ii),
            "positive_candidate_fraction":float(keep.mean()),"isolated_before_fallback":isolated,
            "isolated_fraction_before_fallback":isolated/len(y),"fallback_edges":len(iso),
            "undirected_edges_after_fallback":len(upper.data),
            "connected_components":connected_components(final,directed=False,return_labels=False),
            "candidate_cross_class_share":float((~candidate_same).mean()),
            "retained_cross_class_share":float((~same).mean()),
            "weighted_cross_class_share":float(upper.data[~same].sum()/upper.data.sum())}


def prepare(ds):
    path=OUT/"graph_cache"/(ds+".pt")
    fingerprint=hashlib.sha256(source(ds).read_bytes()).hexdigest()
    if path.exists():
        c=torch.load(path,weights_only=False)
        assert c["sha256"]==fingerprint
        return c
    timings={}; diagnostics=[]
    base=prepare_graphs(ds)
    with contextlib.redirect_stdout(io.StringIO()):
        start=time.perf_counter(); model=make_model(ds)
        counts,entropy=model._compute_neighborhood_entropy()
        timings["preprocessing_and_neighborhood_seconds"]=time.perf_counter()-start
        graphs=dict(base["graphs"])
        inputs={name:base["x"] for name in FIXED}
        zero=base["x"].clone(); zero[:,-1]=0
        for name in ["heom_unit_raw","heom_association_raw","zero_entropy_same_graph"]:
            inputs[name]=zero
        for view,x in [("raw",zero),("entropy",base["x"])]:
            start=time.perf_counter(); ii,jj=model._find_knn_pairs(x.numpy())
            timings[view+"_candidate_search_seconds"]=time.perf_counter()-start
            start=time.perf_counter(); w=model._nmi_pair_weights(ii,jj,counts,entropy)
            timings[view+"_association_seconds"]=time.perf_counter()-start
            diagnostics.append(graph_stats(ii,jj,w,base["y"],ds,view))
            model.prune_nmi_edges=False; model.edge_weight_mode="association"
            model._build_knn_adj(ii,jj,w)
            graphs["heom_unit_"+view]=model.norm_adj.cpu().coalesce()
            model.prune_nmi_edges=True
            model._build_knn_adj(ii,jj,w)
            if view=="raw":
                graphs["heom_association_raw"]=model.norm_adj.cpu().coalesce()
            else:
                torch.testing.assert_close(model.norm_adj.cpu(),base["graphs"]["original"],rtol=1e-6,atol=1e-7)
                graphs["zero_entropy_same_graph"]=model.norm_adj.cpu().coalesce()
                model.edge_weight_mode="uniform"; model._build_knn_adj(ii,jj,w)
                graphs["uniform_same_retained_graph"]=model.norm_adj.cpu().coalesce()
        # Exact original GCN representation and graph for fit-budget control.
        start=time.perf_counter()
        g=load_module("GCN").AnomalyDetectionFramework(random_state=42,**GCN_KW)
        g.df_raw=pd.read_csv(source(ds)); g.target_column="class"; g.anomaly_values=["anomaly"]
        g.preprocess_data(); g._build_knn_graph(g.X_features)
        gc={"x":torch.as_tensor(np.asarray(g.X_features,dtype=np.float32)),"y":base["y"],
            "graphs":{str(a):sparse_blend(g.adj_norm.cpu(),a) for a in ALPHAS}}
        timings["plain_gcn_preprocessing_and_graph_seconds"]=time.perf_counter()-start
    c={"sha256":fingerprint,"y":base["y"],"x":base["x"],"graphs":graphs,
       "inputs":inputs,"gcn":gc,"diagnostics":diagnostics,"graph_stage_timings":timings}
    path.parent.mkdir(parents=True,exist_ok=True); torch.save(c,path)
    return c


def save(ds,seed,name,content,score,seconds,extra=None):
    labeled,evaluation=split(content["y"],seed)
    budget=max(1,math.ceil(int(content["y"][labeled].sum())*len(evaluation)/len(labeled)))
    folder=OUT/"runs"/name/f"seed{seed}"/ds
    folder.mkdir(parents=True,exist_ok=True)
    assignment=np.full(len(score),"unlabeled",object); assignment[labeled]="train"
    pd.DataFrame({"Original_Index":np.arange(len(score)),"Anomaly_Score":score,
                  "True_Label":content["y"],"Split":assignment}).to_csv(folder/"scores.csv",index=False)
    record={"protocol":PROTOCOL,"dataset":ds,"seed":seed,"variant":name,
            "data_sha256":content["sha256"],"elapsed_seconds":seconds,
            **metrics(content["y"][evaluation],score[evaluation],budget),**(extra or {})}
    dump(folder/"metrics.json",record)
    return record


def fixed(ds,seed,c):
    train,_=split(c["y"],seed)
    for name in FIXED:
        p=OUT/"runs"/name/f"seed{seed}"/ds/"metrics.json"
        if p.exists():
            assert json.loads(p.read_text())["data_sha256"]==c["sha256"]
            continue
        # Exact reuse of already fitted mode with the same full labeled set.
        existing=ROOT/"results_rare10/main/NE-GCN"/f"seed{seed}"/ds
        meta=json.loads((existing/"metrics.json").read_text())
        if name in VARIANTS and meta["selected_variant"]==name:
            score=pd.read_csv(existing/"scores.csv").Anomaly_Score.to_numpy()
            save(ds,seed,name,c,score,None,{"exact_score_reuse":str(existing)})
        else:
            content={"x":c["inputs"][name],"y":c["y"]}
            score,seconds=fit(content,c["graphs"][name],train,seed)
            save(ds,seed,name,c,score,seconds)
    print(f"fixed {ds} seed{seed} complete",flush=True)


def budget_control(ds,seed,c):
    folder=OUT/"runs/GCN-budget-matched"/f"seed{seed}"/ds
    if (folder/"metrics.json").exists():
        assert json.loads((folder/"metrics.json").read_text())["data_sha256"]==c["sha256"]
        return
    gc=c["gcn"]; labeled,evaluation=split(c["y"],seed)
    folds=list(StratifiedKFold(2,shuffle=True,random_state=seed+10000).split(labeled,c["y"][labeled]))
    candidates={}; seconds=0.
    for alpha in ALPHAS:
        p=OUT/"gcn_selection"/f"seed{seed}"/ds/(str(alpha)+".json")
        if p.exists():
            r=json.loads(p.read_text()); assert r["data_sha256"]==c["sha256"]
        else:
            aps=[]; elapsed=0.
            for fold,(tr,va) in enumerate(folds):
                assert not np.intersect1d(labeled[va],evaluation).size
                score,t=fit(gc,gc["graphs"][str(alpha)],labeled[tr],seed+1000*(fold+1),GC_CLASS)
                aps.append(float(average_precision_score(c["y"][labeled[va]],score[labeled[va]])))
                elapsed+=t
            r={"alpha":alpha,"fold_AP":aps,"validation_AP":float(np.mean(aps)),
               "training_seconds":elapsed,"data_sha256":c["sha256"]}
            dump(p,r)
        candidates[str(alpha)]=r; seconds+=r["training_seconds"]
    selected=max(ALPHAS,key=lambda a:(candidates[str(a)]["validation_AP"],-ALPHAS.index(a)))
    score,t=fit(gc,gc["graphs"][str(selected)],labeled,seed,GC_CLASS)
    save(ds,seed,"GCN-budget-matched",c,score,seconds+t,
         {"selected_alpha":selected,"inner_fits":14,"final_fits":1,
          "candidates":candidates,"graph_stage_seconds":c["graph_stage_timings"]["plain_gcn_preprocessing_and_graph_seconds"]})
    print(f"budget {ds} seed{seed}: alpha={selected}",flush=True)


def summarize():
    runs=[json.loads(p.read_text()) for p in (OUT/"runs").glob("*/seed*/*/metrics.json")]
    if not runs:return
    write_csv(OUT/"per_run.csv",runs,["variant","dataset","seed","F1_at_B","AUC","AP","elapsed_seconds","selected_alpha"])
    rows=[]
    for variant,ds in sorted({(r["variant"],r["dataset"]) for r in runs}):
        group=[r for r in runs if r["variant"]==variant and r["dataset"]==ds]
        rows.append({"variant":variant,"dataset":ds,"seeds":len(group),
                     **{m:float(np.mean([r[m] for r in group])) for m in ["F1_at_B","AUC","AP"]}})
    write_csv(OUT/"dataset_summary.csv",rows,list(rows[0]))
    macro=[]
    for v in sorted({r["variant"] for r in rows}):
        group=[r for r in rows if r["variant"]==v]
        macro.append({"variant":v,"datasets":len(group),**{m:float(np.mean([r[m] for r in group])) for m in ["F1_at_B","AUC","AP"]}})
    write_csv(OUT/"macro_summary.csv",macro,list(macro[0])); print(json.dumps(macro,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets",nargs="+",default=DATASETS)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--stage",choices=["all","fixed","budget","summary"],default="all")
    args=parser.parse_args(); torch.set_num_threads(2)
    if args.stage=="summary":summarize();return
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/"protocol.json",{"protocol":PROTOCOL,"designed_after_original_results":True,
         "fixed_variants":FIXED,"budget_control_alphas":ALPHAS,"inner_folds":2,
         "inner_fits":14,"final_fits":1,"GCN_settings":GCN_KW,
         "device":"CPU","torch_threads":2,"processor":platform.processor(),"torch":torch.__version__,
         "scope":"main controlled samples; unchanged original study"})
    for ds in args.datasets:
        c=prepare(ds)
        for seed in args.seeds:
            if args.stage in ["all","fixed"]:fixed(ds,seed,c)
            if args.stage in ["all","budget"]:budget_control(ds,seed,c)
    summarize()


if __name__=="__main__":main()
