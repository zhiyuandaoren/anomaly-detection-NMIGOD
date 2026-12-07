# Large-scale experiments

The [manifest](data/manifest.json) records the five prepared source datasets used in the paper, their upstream URLs, and the SHA-256 checksums of the exact CSV inputs. Git tracks the manifest and provenance records. Obtain matching prepared CSV snapshots separately before running the large-scale experiments.

Place each prepared `full.csv` under `large_scale_benchmark/data/<dataset>/`. Use the directory names `campaign`, `creditcard`, `donors`, `celeba`, and `kddcup99`. Each CSV must contain the binary `label` column, with 0 for normal observations and 1 for anomalies. The upstream links identify the source datasets. To reproduce the paper's exact sampled rows, use prepared CSVs that match the checksums in the manifest. The paper's sampling also depends on the row order of these CSVs.

Run the following commands from the project root in the environment described in the [reproduction guide](../README.md).

```powershell
python tools/run_large_size_sweep_20261126.py
python tools/verify_large_size_sweep_20261126.py
```

The runner writes the sampled rows and their source indices, per-object scores, per-run metrics, and the summary report to `results_large_paper/`.
