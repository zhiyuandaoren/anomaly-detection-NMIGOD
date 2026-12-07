#!/usr/bin/env python3
"""测量 GPU CSR spmm 在大规模下的真实每 epoch 耗时与显存, 决定训练设备策略."""
import time
import numpy as np
import scipy.sparse as sp
import torch

torch.backends.cudnn.benchmark = False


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


def bench_gpu(N, D, k, dtype=torch.float32, reps=3):
    free0 = torch.cuda.mem_get_info()[0] / 1e9
    print(f"\n--- GPU: N={N/1e6:.1f}M, D={D}, k={k}, {dtype} ---")
    A = make_csr(N, k)
    X = torch.rand(N, D, dtype=dtype, device="cuda")
    indptr = torch.from_numpy(A.indptr.astype(np.int64)).cuda()
    indices = torch.from_numpy(A.indices.astype(np.int64)).cuda()
    values = torch.from_numpy(A.data.astype(np.float32)).cuda()
    As = torch.sparse_csr_tensor(indptr, indices, values, size=(N, N))
    W1 = torch.rand(D, 128, dtype=dtype, device="cuda")
    W2 = torch.rand(128, 2, dtype=dtype, device="cuda")
    # warmup
    _ = torch.mm(As, torch.mm(X, W1))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        h = torch.relu(torch.mm(As, torch.mm(X, W1)))
        _ = torch.mm(As, torch.mm(h, W2))
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / reps
    used = torch.cuda.max_memory_allocated() / 1e9
    free = torch.cuda.mem_get_info()[0] / 1e9
    print(f"  forward/epoch={dt:.2f}s, 峰值显存={used:.2f}GB, 空闲={free:.2f}GB")
    del X, As, h
    torch.cuda.empty_cache()
    return dt, used


if __name__ == "__main__":
    print(f"GPU 空闲显存: {torch.cuda.mem_get_info()[0]/1e9:.2f} GB")
    bench_gpu(1_000_000, 122, 10)
    bench_gpu(1_600_000, 122, 10)
    try:
        bench_gpu(3_200_000, 122, 10)
    except Exception as e:
        print(f"  3.2M fp32 失败: {str(e)[:100]}")
    try:
        bench_gpu(3_200_000, 122, 10, dtype=torch.float16)
    except Exception as e:
        print(f"  3.2M fp16 失败: {str(e)[:100]}")
    try:
        bench_gpu(4_900_000, 122, 10, dtype=torch.float16)
    except Exception as e:
        print(f"  4.9M fp16 失败: {str(e)[:100]}")
