#!/usr/bin/env python3
"""测量: 1) CPU 完整训练步骤 (前向+反向+优化) 每 epoch 耗时; 2) GPU fp16 spmm 可用性."""
import time
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)


def make_csr(N, k, seed=0):
    rr = np.random.default_rng(seed)
    rows = np.repeat(np.arange(N), k)
    cols = rr.integers(0, N, N * k).astype(np.int64)
    A = sp.coo_matrix((np.ones(N * k), (rows, cols)), shape=(N, N))
    A = A.maximum(A.T).tocsr()
    A = A + sp.eye(N, format="csr")
    deg = np.asarray(A.sum(axis=1)).ravel()
    A = A.tocoo()
    A.data = (1.0 / np.sqrt(deg[A.row])) * (1.0 / np.sqrt(deg[A.col]))
    return A.tocsr()


class GCN2(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(d, h) * 0.1)
        self.w2 = nn.Parameter(torch.randn(h, 2) * 0.1)

    def forward(self, x, A):
        h = F.relu(A @ (x @ self.w1))
        return A @ (h @ self.w2)


def bench_cpu_train(N, D, k, H=128, epochs=5):
    A = make_csr(N, k)
    indptr = torch.from_numpy(A.indptr.astype(np.int64))
    indices = torch.from_numpy(A.indices.astype(np.int64))
    values = torch.from_numpy(A.data.astype(np.float32))
    As = torch.sparse_csr_tensor(indptr, indices, values, size=(N, N))
    x = torch.rand(N, D)
    y = torch.randint(0, 2, (N,))
    mask = torch.rand(N) < 0.15
    m = GCN2(D, H)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    for _ in range(2):  # warmup
        opt.zero_grad()
        logits = m(x, As)
        F.cross_entropy(logits[mask], y[mask]).backward()
        opt.step()
    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        logits = m(x, As)
        F.cross_entropy(logits[mask], y[mask]).backward()
        opt.step()
    dt = (time.perf_counter() - t0) / epochs
    print(f"  CPU 训练: N={N/1e6:.1f}M, D={D}, 每 epoch {dt:.2f}s "
          f"(200 epochs ≈ {dt*200/60:.0f} min)")
    return dt


def bench_gpu_fp16_spmm(N, D, k):
    A = make_csr(N, k)
    indptr = torch.from_numpy(A.indptr.astype(np.int64)).cuda()
    indices = torch.from_numpy(A.indices.astype(np.int64)).cuda()
    values = torch.from_numpy(A.data.astype(np.float16)).cuda()
    As = torch.sparse_csr_tensor(indptr, indices, values, size=(N, N))
    x = torch.rand(N, D, dtype=torch.float16, device="cuda")
    w = torch.rand(D, 128, dtype=torch.float16, device="cuda")
    try:
        _ = As @ (x @ w)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            _ = As @ (x @ w)
        torch.cuda.synchronize()
        print(f"  GPU fp16 spmm: N={N/1e6:.1f}M, {(time.perf_counter()-t0)/3:.2f}s/次 ✓")
        return True
    except Exception as e:
        print(f"  GPU fp16 spmm: 失败 {str(e)[:80]}")
        return False


if __name__ == "__main__":
    torch.set_num_threads(12)
    print(f"CPU 线程数: {torch.get_num_threads()}")
    bench_cpu_train(500_000, 122, 10, epochs=5)
    bench_cpu_train(3_200_000, 122, 10, epochs=3)
    bench_gpu_fp16_spmm(200_000, 122, 10)
