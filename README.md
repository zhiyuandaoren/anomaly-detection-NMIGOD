# NE_GCN

NE_GCN reproduces the neighborhood-enhanced graph convolution experiments for semi-supervised anomaly detection in mixed-attribute data. Each algorithm directory contains its detector. Experiment runners, data preparation scripts, and statistical tools are in `tools/` and `large_scale_benchmark/scripts/`. The [rare10 experiment configuration](experiment_config_rare10.json) records the current low-anomaly-prevalence protocol.

## Environment

From the project root, create a Python 3.12 environment. The commands below use Windows PowerShell.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
```

For a CPU-only setup, install the CPU build following the [PyTorch installation guide](https://pytorch.org/get-started/locally/) before installing the remaining requirements. The November 26, 2026 GPU benchmark used PyTorch 2.7.1 with CUDA 11.8. To reproduce that environment, install the following build before installing the remaining requirements.

```powershell
& $python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
```

Install these optional dependencies if you need to generate paper figures, process documents, or convert data formats.

```powershell
& $python -m pip install matplotlib networkx pillow openpyxl pypdf reportlab
```

## Small-scale experiments

The small datasets are in `datasets/` for the earlier protocol, `datasets_original_ratio/` for the original anomaly proportions, and `datasets_rare10/` for the current low-prevalence protocol. The low-prevalence data include the source-row indices, a manifest, and the sampling protocol. For a first run, use the following checks and train NE-GCN on Iris with one seed.

```powershell
& $python tools/test_nmigod_method.py
& $python tools/test_crossfit_eval.py
& $python tools/test_paper_baselines.py
& $python tools/verify_rare10_implementation.py
& $python tools/run_rare10_study.py optimize --datasets iris --seeds 42
```

| Experiment | Entry point |
| --- | --- |
| Current low-prevalence semi-supervised experiments | Run `tools/run_rare10_study.py optimize`, then run the same script with `baselines`. |
| Current low-prevalence unsupervised baselines | `tools/run_paper_baselines.py --methods NIEOD ADFNR DASOD --data-root datasets_rare10 --output results_rare10/unsupervised` |
| Supplemental low-prevalence ablations | `tools/run_rare10_review_supplement.py` |
| Earlier cross-fit evaluation and original-prevalence experiments | `tools/crossfit_eval.py` and `tools/run_original_ratio_analysis.py` |

Omit `--datasets` and `--seeds` to run the full experiment. Use `--help` on the experiment scripts to see the available options. See the [NE-GCN method guide](NE_GCN/README.md) and the [cross-fit evaluation protocol](reports/crossfit_protocol.md) for details.

## Large-scale experiments

The five large benchmark CSVs are provided separately from the Git checkout. See the [large-data guide](large_scale_benchmark/README.md) for input paths, upstream sources, and SHA-256 checksums. With those inputs in place, the runner generates the fixed-size samples, trains NE-GCN, GCN, and GCN-LOF with seeds 42, 7, and 123, and writes the metrics and report to `results_large_paper/`.

| Dataset | Sample size |
| --- | ---: |
| Campaign | 40,000 |
| CreditCard | 60,000 |
| Donors | 80,000 |
| CelebA | 100,000 |
| KDDCup99 | 150,000 |

```powershell
& $python tools/run_large_size_sweep_20261126.py
& $python tools/verify_large_size_sweep_20261126.py
```

## Tables and curves

After completing the small-scale experiments, the five large-scale experiments, and the supplemental ablations, run the following commands from the project root.

```powershell
& $python tools/audit_rare10_study.py --unsupervised
& $python tools/run_rare10_study.py summarize
& $python tools/audit_rare10_review.py
& $python tools/analyze_rare10_review.py
& $python tools/build_rare10_paper.py
& $python tools/draw_rare10_curves.py
```

The scripts write scores, metrics, graph caches, and LaTeX tables to `results_rare10/` and curves to `images/rare10_curves/`.
