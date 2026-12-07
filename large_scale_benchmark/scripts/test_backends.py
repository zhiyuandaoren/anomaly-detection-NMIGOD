#!/usr/bin/env python3
"""验证 torch CSR spmm (GPU/CPU) 与 pynndescent 的性能, 确认基准测试方案可行."""
import time
import numpy as np
import scipy.sparse as sp
import torch

rng = np.random.default_rng(0)


def make_csr(N, k, seed=0):
    """构造 N×N 对称 kNN 图 (含自环) 的规范化 CSR 邻接矩阵."""
    rr = np.random.default_rng(seed)
    rows = np.repeat(np.arange(N), k)
    cols = rr.integers(0, N, N * k).astype(np.int64)
    A = sp.coo_matrix((np.ones(N * k), (rows, cols)), shape=(N, N))
    A = A.maximum(A.T).tocsr()
    A = A + sp.eye(N, format="csr")
    deg = np.asarray(A.sum(axis=1)).ravel()
    A.data = 1.0 / np.sqrt(deg[A.indices])  # 注意: 列方向, 与 torch 版本等价
    A = A.tocoo()
    A.data = A.data * (1.0 / np.sqrt(deg[A.col]))  # D^-1/2 A D^-1/2
    A = A.tocsr()
    return A, deg


def test_spmm(N=1_000_000, D=122, k=10, device="cuda"):
    print(f"--- CSR spmm: N={N}, D={D}, k={k}, device={device} ---")
    A, _ = make_csr(N, k)
    nnz = A.nnz
    X = torch.rand(N, D, dtype=torch.float32, device=device)
    indptr = torch.from_numpy(A.indptr.astype(np.int64)).to(device)
    indices = torch.from_numpy(A.indices.astype(np.int64)).to(device)
    values = torch.from_numpy(A.data.astype(np.float32)).to(device)
    As = torch.sparse_csr_tensor(indptr, indices, values,
                                 size=(N, N), device=device)
    W = torch.rand(D, 128, dtype=torch.float32, device=device)
    # warmup
    t0 = time.perf_counter()
    out = torch.mm(As, torch.mm(X, W))
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    print(f"  nnz={nnz/1e6:.0f}M, forward={t1-t0:.2f}s")
    # 验证数值 (与 scipy 对比, 小 N)
    if N <= 200_000:
        Xn = X.cpu().numpy()
        Wn = W.cpu().numpy()
        ref = A @ (Xn @ Wn)
        err = np.abs(out.cpu().numpy() - ref).max()
        print(f"  与 scipy 对比 max err = {err:.2e}")
    return t1 - t0


def test_cpu_spmm():
    t = test_spmm(500_000, 122, 10, "cpu")
    print(f"  CPU 500k: {t:.2f}s")
    t = test_spmm(3_200_000, 122, 10, "cpu")
    print(f"  CPU 3.2M: {t:.2f}s")


def test_pynndescent(N=1_000_000, D=122, k=11):
    print(f"--- pynndescent: N={N}, D={D}, k={k} ---")
    import pynndescent
    X = np.random.default_rng(1).random((N, D)).astype(np.float32)
    t0 = time.perf_counter()
    idx = pynndescent.NNDescent(X, n_neighbors=k, n_jobs=-1)
    ind, dist = idx.neighbor_graph
    t1 = time.perf_counter()
    self_ok = np.array_equal(ind[:, 0], np.arange(N))
    print(f"  构建+查询: {t1-t0:.2f}s, 首列为自身: {self_ok}")


if __name__ == "__main__":
    test_spmm(200_000, 122, 10, "cuda")
    test_cpu_spmm()
    test_pynndescent(500_000, 122, 11)
