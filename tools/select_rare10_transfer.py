"""Freeze a large-sample propagation choice using main inner validation only."""
import json
import statistics
import hashlib

from run_multiseed import DATASETS, SEEDS
from run_rare10_study import OUT, VARIANTS, source


def select():
    records = []
    for ds in DATASETS:
        fingerprint = hashlib.sha256(source(ds).read_bytes()).hexdigest()
        for seed in SEEDS:
            folder = OUT / "selection" / f"seed{seed}" / ds
            for variant in VARIANTS:
                path = folder / (variant + ".json")
                record = json.loads(path.read_text(encoding="utf-8"))
                assert record["variant"] == variant
                assert record["data_sha256"] == fingerprint
                records.append({"dataset": ds, "seed": seed, "variant": variant,
                                "validation_AP": record["validation_AP"],
                                "data_sha256": record["data_sha256"]})
    means = {v: statistics.mean(r["validation_AP"] for r in records if r["variant"] == v)
             for v in VARIANTS}
    choice = max(VARIANTS, key=lambda v: (means[v], -VARIANTS.index(v)))
    audit = {"selection_source": "main-task labeled-only inner-fold AP",
             "outer_runs": len(DATASETS) * len(SEEDS), "variant_mean_validation_AP": means,
             "selected_variant": choice, "tie_break_order": VARIANTS,
             "large_evaluation_labels_used": False, "records": records}
    path = OUT / "large_transfer_selection.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == audit, "Frozen selection changed"
    else:
        path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    select()
