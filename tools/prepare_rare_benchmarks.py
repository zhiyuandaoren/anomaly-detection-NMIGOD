"""Create reproducible rare-positive tasks without modifying source snapshots."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from run_multiseed import DATASETS, FILE_MAP

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets_rare10"
CAP = 0.10
SEED = 20261104


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(dataset, source, folder, label="class", positive="anomaly"):
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    positives = [i for i, row in enumerate(rows) if row[label] == positive]
    negatives = [i for i, row in enumerate(rows) if row[label] != positive]
    # 1/10 cap: a/(n+a) <= .1 iff a <= floor(n/9).
    target = min(len(positives), len(negatives) // 9)
    if target < 5:
        raise ValueError(f"Too few positives for a repeatable labeled task: {dataset}")
    rng = random.Random(SEED + int(hashlib.sha256(dataset.encode()).hexdigest()[:8], 16))
    selected = sorted(negatives + rng.sample(positives, target))
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (FILE_MAP.get(dataset, dataset + ".csv"))
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows[i] for i in selected)
    index_file = folder / (dataset + "_source_indices.json")
    index_file.write_text(json.dumps(selected), encoding="utf-8")
    kept = [rows[i] for i in selected]
    assert sum(r[label] != positive for r in kept) == len(negatives)
    assert sum(r[label] == positive for r in kept) / len(kept) <= CAP + 1e-12
    assert len(set(selected)) == len(selected)
    return {"dataset": dataset, "file": destination.name,
            "source": source.relative_to(ROOT).as_posix(),
            "source_sha256": digest(source), "sha256": digest(destination),
            "source_objects": len(rows), "source_anomalies": len(positives),
            "objects": len(kept), "normals": len(negatives), "anomalies": target,
            "anomaly_ratio": target / len(kept), "attributes": len(fields) - 1,
            "sampling_seed": SEED, "index_file": index_file.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--small-only", action="store_true")
    scope.add_argument("--large-only", action="store_true")
    args = parser.parse_args()
    batches = []
    if not args.large_only:
        rows = [prepare(ds, ROOT / "datasets_original_ratio" /
                        FILE_MAP.get(ds, ds + ".csv"), OUT) for ds in DATASETS]
        batches.append((OUT, rows))
    if args.large_only:
        from run_large_semi_current import OUT as LARGE_SOURCE, SIZE, SOURCE, prepared

        for dataset in SOURCE:
            prepared(dataset)
        rows = [prepare(ds, LARGE_SOURCE / "prepared" / f"{ds}_n{SIZE}.csv", OUT / "large", "label", "1")
                for ds in SOURCE]
        batches.append((OUT / "large", rows))
    for folder, rows in batches:
        with (folder / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (folder / "protocol.json").write_text(json.dumps({
            "protocol": "rare10_v1", "maximum_positive_fraction": CAP,
            "sampling_seed": SEED, "retain_all_normals": True,
            "change_label_mapping": False, "selection": "uniform_without_replacement",
            "selection_uses_model_scores": False,
            "interpretation": "controlled downsampled binary tasks, not source prevalence",
        }, indent=2), encoding="utf-8")
        for row in rows:
            print(f"{row['dataset']}: n={row['objects']} anomalies={row['anomalies']} "
                  f"({row['anomaly_ratio']:.2%})", flush=True)


if __name__ == "__main__":
    main()
