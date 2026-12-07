"""Run the fixed-size comparison for the five large datasets in the paper."""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import importlib.util
import io
import json
import math
import time
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "large_scale_benchmark" / "data"
OUT = ROOT / "results_large_paper"
REPORT = OUT / "report.md"
SAMPLE_SIZES = {
    "campaign": 40_000,
    "creditcard": 60_000,
    "donors": 80_000,
    "celeba": 100_000,
    "kddcup99": 150_000,
}
SIZES = tuple(SAMPLE_SIZES.values())
SEEDS = (42, 7, 123)
DATASETS = tuple(SAMPLE_SIZES)
METHODS = ("NE-GCN", "GCN", "GCN-LOF")
SOURCE_FILES = {name: SOURCE_DIR / name / "full.csv" for name in DATASETS}
DATA_LABELS = {"campaign": "Campaign", "creditcard": "CreditCard", "donors": "Donors",
               "celeba": "CelebA", "kddcup99": "KDDCup99"}
# Preserve the original dataset indices used to seed the samples in the paper.
SOURCE_SEED_OFFSETS = {"campaign": 9, "creditcard": 1, "donors": 7, "celeba": 8, "kddcup99": 4}
PARAMS = dict(k_neighbors=10, hidden1=128, hidden2=128, epochs=200,
              lr=0.01, labeled_ratio=0.2, dropout=0.5, weight_decay=5e-4)
PROTOCOL = "paper_large_five_v1"


def load_module(method):
    rel = {"NE-GCN": "NE_GCN/detector.py", "GCN": "GCN/detector.py",
           "GCN-LOF": "GCN-LOF/detector.py"}[method]
    spec = importlib.util.spec_from_file_location(
        "size_sweep_" + method.replace("-", "_"), ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_frame(dataset):
    path = SOURCE_FILES[dataset]
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, low_memory=False)
    if "label" not in frame:
        raise ValueError(f"missing label column: {path}")
    frame["label"] = frame["label"].astype(int)
    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError(f"non-binary labels: {path}")
    return frame


def chosen_source_indices(labels, dataset, size):
    """Return an exact-size nested sample, capped at 10% anomalies.

    Per-class permutations are fixed by dataset-specific seeds.  A requested
    size therefore contains the rows of every smaller requested size, subject
    to the same anomaly cap used by the latest manuscript's large tasks.
    """
    if size > len(labels):
        raise ValueError(f"{dataset} has only {len(labels)} rows; requested {size}")
    seed = 20261104 + 7919 * SOURCE_SEED_OFFSETS[dataset]
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=int)
    normal = np.flatnonzero(labels == 0)
    anomaly = np.flatnonzero(labels == 1)
    normal = normal[rng.permutation(len(normal))]
    anomaly = anomaly[rng.permutation(len(anomaly))]
    prevalence = min(0.10, len(anomaly) / len(labels))
    n_anomaly = min(len(anomaly), int(round(size * prevalence)))
    n_normal = size - n_anomaly
    if n_normal > len(normal):
        raise ValueError(f"insufficient normal rows for {dataset}/{size}")
    indices = np.sort(np.concatenate([normal[:n_normal], anomaly[:n_anomaly]]))
    return indices


def read_source_rows(dataset, indices):
    """Read chosen source rows in bounded chunks, retaining their original order."""
    chunks, offset = [], 0
    for chunk in pd.read_csv(SOURCE_FILES[dataset], low_memory=False, chunksize=100_000):
        lo, hi = np.searchsorted(indices, [offset, offset + len(chunk)])
        if hi > lo:
            chunks.append(chunk.iloc[indices[lo:hi] - offset])
        offset += len(chunk)
        if offset > indices[-1]:
            break
    return pd.concat(chunks, ignore_index=True)


def prepared(dataset, size):
    folder = OUT / "prepared"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{dataset}_n{size}.csv"
    if not path.exists():
        source_labels = pd.read_csv(SOURCE_FILES[dataset], usecols=["label"]).label.to_numpy(dtype=int)
        indices = chosen_source_indices(source_labels, dataset, size)
        np.save(folder / f"{dataset}_n{size}_source_indices.npy", indices)
        frame = read_source_rows(dataset, indices)
        frame.to_csv(path, index=False)
    frame = pd.read_csv(path, low_memory=False)
    if len(frame) != size or not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError(f"invalid prepared sample: {path}")
    return frame


def split_masks(y, seed):
    indices = np.arange(len(y))
    labeled, evaluation = train_test_split(
        indices, test_size=0.8, random_state=seed, stratify=y)
    return np.sort(labeled), np.sort(evaluation)


def inject_split(model, labeled, evaluation):
    n = len(model.y_true)
    model.train_mask = np.zeros(n, dtype=bool)
    model.val_mask = np.zeros(n, dtype=bool)
    model.test_mask = np.zeros(n, dtype=bool)
    model.unlabeled_mask = np.zeros(n, dtype=bool)
    model.train_mask[labeled] = True
    model.unlabeled_mask[evaluation] = True
    model.labeled_mask = model.train_mask.copy()
    model.eval_mask = model.unlabeled_mask


def prepare_features(method, dataset, size, data, y, kwargs):
    """Cache only label-free features and graph; every split fits a fresh model."""
    cache = OUT / "graph_cache" / method / f"{dataset}_n{size}.pt"
    fingerprint = hashlib.sha256((OUT / "prepared" / f"{dataset}_n{size}.csv").read_bytes()).hexdigest()
    if cache.exists():
        content = torch.load(cache, map_location="cpu", weights_only=False)
        assert content["sample_sha256"] == fingerprint
        return content
    print("  Preparing label-free features and graph", flush=True)
    started = time.perf_counter()
    model = load_module(method).AnomalyDetectionFramework(random_state=42, **dict(kwargs, epochs=0))
    model.device = torch.device("cpu")
    model.df_raw, model.target_column, model.anomaly_values = data, "label", ["1"]
    labeled, evaluation = split_masks(y, 42)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        model.preprocess_data()
        assert np.array_equal(model.y_true.to_numpy(dtype=int), y)
        model._split_data = MethodType(lambda self: inject_split(self, labeled, evaluation), model)
        model.train_model()
    content = {"sample_sha256": fingerprint,
               "x": (model.X_gcn_tensor if method == "NE-GCN" else model.X_tensor).cpu(),
               "graph": (model.norm_adj if method == "NE-GCN" else model.adj_norm).cpu().coalesce(),
               "preparation_seconds": time.perf_counter() - started}
    if method == "GCN-LOF":
        content["lof_scores"] = model.model.lof_scores.cpu()
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(content, cache)
    cache.with_suffix(".log").write_text(captured.getvalue(), encoding="utf-8")
    del model
    gc.collect()
    print(f"  Prepared graph in {content['preparation_seconds']:.1f}s", flush=True)
    return content


def train_scores(method, content, y, labeled, seed, device_override=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    extra = {"lof_scores": content["lof_scores"], "alpha": .5, "beta": 1.0} if method == "GCN-LOF" else {}
    classifier = load_module(method).GCNClassifier(
        content["x"].shape[1], hidden1=128, hidden2=128, dropout=.5, **extra).to(device)
    x, graph = content["x"].to(device), content["graph"].to(device)
    target = torch.as_tensor(y[labeled], dtype=torch.long, device=device)
    train_mask = np.zeros(len(y), dtype=bool)
    train_mask[labeled] = True
    train_idx = torch.as_tensor(train_mask, dtype=torch.bool, device=device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=.01, weight_decay=5e-4)
    classifier.train()
    for epoch in range(200):
        optimizer.zero_grad()
        logits, _ = classifier(x, graph)
        class_logits = torch.stack((-.5 * logits, .5 * logits), dim=1) if method == "GCN-LOF" else logits
        loss = torch.nn.functional.cross_entropy(class_logits[train_idx], target)
        if not torch.isfinite(loss):
            raise ValueError(f"non-finite training loss at epoch {epoch + 1}")
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1}/200 loss={loss.item():.6f}", flush=True)
    classifier.eval()
    with torch.no_grad():
        logits, _ = classifier(x, graph)
        scores = (torch.sigmoid(logits) if method == "GCN-LOF" else torch.softmax(logits, dim=1)[:, 1]).cpu().numpy()
    return scores, str(device)


def run_one(method, dataset, size, seed, force=False):
    folder = OUT / method / f"seed{seed}" / dataset / f"n{size}"
    result_path = folder / "metrics.json"
    if result_path.exists() and not force:
        cached = json.loads(result_path.read_text(encoding="utf-8"))
        if cached.get("protocol") == PROTOCOL:
            return cached
    data = prepared(dataset, size)
    y = data["label"].to_numpy(dtype=int)
    labeled, evaluation = split_masks(y, seed)
    if y[labeled].sum() == 0 or y[labeled].sum() == len(labeled):
        raise ValueError(f"both classes required in labeled split: {dataset}/{size}/{seed}")
    kwargs = dict(PARAMS)
    if method == "GCN-LOF":
        kwargs.update(lof_neighbors=10, alpha=0.5, beta=1.0)
    if method == "NE-GCN":
        kwargs["propagation_mode"] = "retain075"
    started = time.perf_counter()
    try:
        content = prepare_features(method, dataset, size, data, y, kwargs)
        train_start = time.perf_counter()
        retry_cpu = False
        try:
            scores, device = train_scores(method, content, y, labeled, seed)
        except torch.cuda.OutOfMemoryError:
            retry_cpu = True
        if retry_cpu:
            print("  GPU memory exhausted; refitting from scratch on CPU in float32", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            scores, device = train_scores(method, content, y, labeled, seed, device_override="cpu")
        train_seconds = time.perf_counter() - train_start
        scores = np.asarray(scores, dtype=float).reshape(-1)
        if len(scores) != size or not np.isfinite(scores).all():
            raise ValueError(f"invalid scores: {method}/{dataset}/{size}")
        budget = max(1, math.ceil(int(y[labeled].sum()) * len(evaluation) / len(labeled)))
        held_scores, held_y = scores[evaluation], y[evaluation]
        order = np.argsort(-held_scores, kind="stable")
        tp = int(held_y[order[:budget]].sum())
        metrics = {"F1": 2 * tp / (budget + int(held_y.sum())),
                   "AUC": float(roc_auc_score(held_y, held_scores)),
                   "AUPRC": float(average_precision_score(held_y, held_scores))}
        row = {"protocol": PROTOCOL, "method": method,
               "dataset": dataset, "size": size, "seed": seed,
               "n_anomalies": int(y.sum()), "n_labeled": len(labeled),
               "n_evaluation": len(evaluation), "inspection_count": budget,
               **metrics, "elapsed_seconds": time.perf_counter() - started,
               "parameters": kwargs, "device": device, "torch_version": torch.__version__,
               "cpu_threads": torch.get_num_threads(), "gpu_oom_cpu_retry": retry_cpu,
               "preparation_seconds": content["preparation_seconds"], "training_seconds": train_seconds,
               "source_sha256": hashlib.sha256(SOURCE_FILES[dataset].read_bytes()).hexdigest(),
               "sample_sha256": hashlib.sha256((OUT / "prepared" / f"{dataset}_n{size}.csv").read_bytes()).hexdigest()}
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("Original_Index", "Anomaly_Score", "True_Label", "Split"))
            labels = np.full(size, "unlabeled", dtype=object)
            labels[labeled] = "train"
            writer.writerows((i, float(scores[i]), int(y[i]), labels[i]) for i in range(size))
        result_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
        return row
    finally:
        del data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def write_report(rows):
    rows = sorted(rows, key=lambda r: (r["size"], DATASETS.index(r["dataset"]),
                                       METHODS.index(r["method"]), r["seed"]))
    rows = [r for r in rows if SAMPLE_SIZES[r["dataset"]] == r["size"]]
    report = ["# 五个大数据集的三种半监督算法实验", "",
              "## 实验范围与设置", "",
              f"已完成 {len(rows)}/45 次拟合。每个数据集使用一个指定规模，运行三种算法及三个种子。", "",
              "| 数据集 | 对象数 | 标注训练对象 | 留出评估对象 |", "|---|---:|---:|---:|"]
    for ds, size in SAMPLE_SIZES.items():
        report.append(f"| {DATA_LABELS[ds]} | {size:,} | {size//5:,} | {size*4//5:,} |")
    report += ["", "NE-GCN 使用固定单尺度传播及自保留系数 0.75（retain075）；GCN、GCN-LOF 使用各自现有实现。三个分层划分种子为 42、7、123，各算法共享完全相同的输入行和划分。使用全部 20% 标注对象训练，80% 对象仅在训练后评估。", "",
               "网络和训练参数：两层 GCN、128 个隐藏单元、200 epochs、k=10、dropout=0.5，Adam 学习率 0.01、weight decay=0.0005、未加权交叉熵。GCN-LOF 使用 10 个 LOF 邻居、alpha=0.5、beta=1。每个种子均独立初始化并从头训练，只缓存与标签无关的图和特征。", "",
               "从 large_scale_benchmark/data/<数据集>/full.csv 按既有二分类标签分层无放回抽样，保持完整源文件异常率，超过 10% 时将异常率固定为 10%；对象数为异常率控制后的实际输入行数。每个数据集沿用论文实验的固定抽样种子，保留源行序并另存源行索引。", "",
               "F1 检查预算 B=ceil(标注异常对象数 × 留出对象数 / 标注对象数)，按留出异常分数降序选择前 B 个对象，并列按源行序。AUC 为 ROC AUC，AUPRC 为 average precision，均仅在 80% 留出对象上计算；没有利用留出标签调参或翻转分数。", "",
               "实现说明：NE-GCN 在混合属性大样本上沿用现有 kd-tree / ball-tree 候选并集与 HEOM 复排路径，可能遗漏全局最近邻；本实验未单独评估近邻召回率。不同方法使用各自的特征构建和传播算子。", "",
               "## 结果表", "", "单元格为三个种子的均值 ± 样本标准差。未满三个种子的行明确显示完成数，不作为最终结果。", "",
               "| 数据集 | 对象数 | 方法 | 完成种子 | F1 | AUC | AUPRC |", "|---|---:|---|---:|---:|---:|---:|"]
    for ds, size in SAMPLE_SIZES.items():
        for method in METHODS:
            subset = [r for r in rows if r["dataset"] == ds and r["method"] == method]
            cells = []
            for metric in ("F1", "AUC", "AUPRC"):
                values = [r[metric] for r in subset]
                cells.append(f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}" if len(values) == 3 else "待完成")
            report.append(f"| {DATA_LABELS[ds]} | {size:,} | {method} | {len(subset)}/3 | " + " | ".join(cells) + " |")
    report += ["", "## 五个数据集的宏平均", "", "先对每个数据集的三个种子取均值，再对五个数据集等权平均。数据集和规模同时改变，该表用于比较三种算法，不用于隔离样本量的因果影响。", "",
               "| 方法 | F1 | AUC | AUPRC |", "|---|---:|---:|---:|"]
    for method in METHODS:
        subset = [r for r in rows if r["method"] == method]
        cells = [f"{np.mean([r[m] for r in subset]):.4f}" for m in ("F1", "AUC", "AUPRC")] if len(subset) == 15 else ["待完成"] * 3
        report.append(f"| {method} | " + " | ".join(cells) + " |")
    report += ["", "## 实际样本统计", "", "| 数据集 | 对象数 | 异常数 | 异常比例 |", "|---|---:|---:|---:|"]
    for ds, size in SAMPLE_SIZES.items():
        path = OUT / "prepared" / f"{ds}_n{size}.csv"
        if path.exists():
            labels = pd.read_csv(path, usecols=["label"]).label
            report.append(f"| {DATA_LABELS[ds]} | {size:,} | {int(labels.sum()):,} | {100*labels.mean():.4f}% |")
    report += ["", "## 记录与复核", "",
               "原始记录目录：`results_large_paper/`。`per_run.csv` 保存逐次运行指标，`prepared/` 保存输入及源行索引，每次拟合均保存 `metrics.json` 和逐对象 `scores.csv`。`graph_cache/` 保存各算法的无标签图与特征。", "",
               "运行入口为 `tools/run_large_size_sweep_20261126.py`。`tools/verify_large_size_sweep_20261126.py` 从逐对象分数独立重算指标，并检查共享划分与样本身份。", ""]
    versions = sorted({r.get("torch_version", "未记录（早期 CPU 运行）") for r in rows})
    devices = sorted({r["device"] for r in rows})
    report += [f"运行设备记录：{', '.join(devices)}；PyTorch：{', '.join(versions)}。GPU 为 NVIDIA GeForce GTX 1060 6GB，训练使用 float32；耗时只保留作运行记录，不构成方法间速度比较。", ""]
    audit_file = OUT / "audit.json"
    if audit_file.exists():
        audit = json.loads(audit_file.read_text(encoding="utf-8"))
        if audit.get("complete"):
            report += [f"已从逐对象分数重算 {audit['completed_runs']} 次拟合的指标。{audit['source_inputs_verified']} 份输入与源行索引核对一致。", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "per_run.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    invalid = set(args.sizes) - set(SIZES)
    if invalid:
        raise SystemExit(f"sizes must be selected from {SIZES}; invalid={sorted(invalid)}")
    selected = [name for name in args.datasets if SAMPLE_SIZES[name] in args.sizes]
    missing = [SOURCE_FILES[name].relative_to(ROOT).as_posix() for name in selected
               if not SOURCE_FILES[name].is_file()]
    if missing:
        parser.error("Missing prepared inputs. See large_scale_benchmark/README.md:\n  " +
                     "\n  ".join(missing))
    torch.set_num_threads(1)
    rows = []
    for size in args.sizes:
        for dataset in args.datasets:
            if SAMPLE_SIZES[dataset] != size:
                continue
            for method in args.methods:
                for seed in args.seeds:
                    print(f"Running n={size} {dataset} {method} seed={seed}", flush=True)
                    row = run_one(method, dataset, size, seed, args.force)
                    rows.append(row)
                    print(f"  F1={row['F1']:.4f} AUC={row['AUC']:.4f} AUPRC={row['AUPRC']:.4f} elapsed={row['elapsed_seconds']:.1f}s", flush=True)
                    write_report([json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("*/seed*/*/n*/metrics.json")])
    # Include cached rows when a partial invocation is used.
    all_rows = []
    for path in OUT.glob("*/seed*/*/n*/metrics.json"):
        all_rows.append(json.loads(path.read_text(encoding="utf-8")))
    write_report(all_rows)
    print(f"Wrote {REPORT} and {OUT / 'per_run.csv'}", flush=True)


if __name__ == "__main__":
    main()
