"""Recompute supplemental metrics and write graph and timing diagnostics."""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run_rare10_review_supplement import OUT, FIXED, ALPHAS, prepare, fit, GC_CLASS
from run_multiseed import DATASETS, SEEDS
from run_rare10_study import split, metrics

ROOT=Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(2)
    diagnostics=[];times=[];checked=[]
    for ds in DATASETS:
        c=prepare(ds)
        for item in c['diagnostics']:
            item=dict(item)
            n=item['candidate_directed_edges']
            item['retained_directed_fraction_after_fallback']=(round(n*item['positive_candidate_fraction'])+item['fallback_edges'])/n
            assert 0<item['retained_directed_fraction_after_fallback']<=1
            diagnostics.append(item)
        times.append({'dataset':ds,**c['graph_stage_timings']})
        for seed in SEEDS:
            labeled,evaluation=split(c['y'],seed)
            budget=max(1,math.ceil(int(c['y'][labeled].sum())*len(evaluation)/len(labeled)))
            for variant in FIXED+['GCN-budget-matched']:
                folder=OUT/'runs'/variant/f'seed{seed}'/ds
                r=json.loads((folder/'metrics.json').read_text())
                score=pd.read_csv(folder/'scores.csv')
                assert len(score)==len(c['y']) and np.isfinite(score.Anomaly_Score).all()
                assert np.array_equal(score.Original_Index,np.arange(len(c['y'])))
                assert np.array_equal(score.True_Label,c['y'])
                assert np.array_equal(np.flatnonzero(score.Split.eq('train')),labeled)
                assert r['data_sha256']==c['sha256']
                recomputed=metrics(c['y'][evaluation],score.Anomaly_Score.to_numpy()[evaluation],budget)
                for m in ['F1_at_B','AUC','AP']:
                    assert abs(recomputed[m]-r[m])<1e-12,(ds,seed,variant,m)
                assert recomputed['budget']==r['budget']
                if variant=='GCN-budget-matched':
                    assert r['inner_fits']==14 and r['final_fits']==1
                    chosen=max(ALPHAS,key=lambda a:(r['candidates'][str(a)]['validation_AP'],-ALPHAS.index(a)))
                    assert chosen==r['selected_alpha']
                    for candidate in r['candidates'].values():
                        assert abs(np.mean(candidate['fold_AP'])-candidate['validation_AP'])<1e-14
                checked.append({'dataset':ds,'seed':seed,'variant':variant,'metric_match':True})
    pd.DataFrame(diagnostics).to_csv(OUT/'graph_diagnostics.csv',index=False)
    pd.DataFrame(times).to_csv(OUT/'graph_stage_timings.csv',index=False)
    pd.DataFrame(checked).to_csv(OUT/'metric_recomputation_checks.csv',index=False)
    # Check that the zero-retention control exactly reproduces the native GCN.
    c=prepare('zoo');labeled,_=split(c['y'],42)
    score,_=fit(c['gcn'],c['gcn']['graphs']['0.0'],labeled,42,GC_CLASS)
    original=pd.read_csv(ROOT/'results_rare10/main/GCN/seed42/zoo/scores.csv').Anomaly_Score.to_numpy()
    error=float(np.max(np.abs(score-original)))
    assert error<1e-6,error
    result={'runs_recomputed':len(checked),'datasets':len(DATASETS),'graph_views':len(diagnostics),
        'zero_retention_native_GCN_max_score_error':error,
        'held_out_selection_rule':'no held-out label in candidate AP; all choices match labeled-only records',
        'independent_confirmation':False}
    assert len(checked)==800
    (OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
