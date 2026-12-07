"""Small equation-level checks for the corrected paper baselines."""

import importlib.util
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.replace("/", "_"), ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def brute_contribution(values, radius, numeric):
    n = len(values)
    if numeric:
        mask = np.abs(values[:, None] - values[None, :]) <= radius + 1e-9
    else:
        mask = values[:, None] == values[None, :]

    def covering(m):
        unique = np.unique(m, axis=0)
        sizes = unique.sum(axis=1)
        p = sizes / m.shape[0]
        entropy = -np.sum(p[p > 0] * np.log2(p[p > 0]))
        return entropy, sizes.mean()

    full_entropy, _ = covering(mask)
    result = []
    for i in range(n):
        reduced = np.delete(np.delete(mask, i, axis=0), i, axis=1)
        minus_entropy, avg_size = covering(reduced)
        rne = (1 - minus_entropy / full_entropy
               if full_entropy > 0 and minus_entropy < full_entropy else 0.0)
        size = mask[i].sum()
        rnc = size - avg_size
        nod = (rne * (n - abs(rnc)) / (2 * n) if rnc > 0 else
               rne * np.sqrt((n + abs(rnc)) / (2 * n)))
        result.append((1 - nod) * np.sqrt(size / n))
    return np.array(result)


def main():
    nieod = load("NIEOD/detector.py").AnomalyDetectionFramework
    for values, radius, numeric in ((np.array([0.0, 0.2, 0.4, 0.9]), 0.31, True),
                                     (np.array([0, 0, 1, 2, 2]), 0.0, False)):
        actual = nieod._exact_attribute_scores(values, numeric, radius, len(values))
        expected = brute_contribution(values, radius, numeric)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    layer = load("GCN-LOF/detector.py").GraphConvolution(1, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1)
    x = torch.tensor([[0.0], [1.0], [2.0]], requires_grad=True)
    edges = torch.tensor([[0, 0], [1, 2]])
    adj = torch.sparse_coo_tensor(edges, torch.ones(2), (3, 3)).coalesce()
    lof = torch.tensor([0.0, 0.5, 1.0])
    output = layer(x, adj, lof, alpha=0.5, beta=1.0)
    expected = np.exp(-0.5) * 1.5 + np.exp(-2) * 4.0
    assert abs(output[0, 0].item() - expected) < 1e-6
    output.sum().backward()
    assert torch.isfinite(x.grad).all()
    print("NIEOD neighborhood removal and GCN-LOF dynamic messages: passed")


if __name__ == "__main__":
    main()
