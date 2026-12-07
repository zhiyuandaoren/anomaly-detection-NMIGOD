#!/usr/bin/env python3
"""验证: 1) CSR spmm 的反向传播; 2) 分块+邻域扩展 GCN 与全批量在数学上一致."""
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


def to_torch_csr(A, device):
    return torch.sparse_csr_tensor(
        torch.from_numpy(A.indptr.astype(np.int64)).to(device),
        torch.from_numpy(A.indices.astype(np.int64)).to(device),
        torch.from_numpy(A.data.astype(np.float32)).to(device),
        size=A.shape, device=device)


class GC(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(d, h) * 0.1)
        self.w2 = nn.Parameter(torch.randn(h, 2) * 0.1)

    def full(self, x, A):
        h = F.relu(A @ (x @ self.w1))
        return A @ (h @ self.w2)

    def blocked(self, x, A, bs=7):
        N = x.shape[0]
        outs = []
        for r0 in range(0, N, bs):
            r1 = min(r0 + bs, N)
            sub = A[r0:r1]  # CSR 行切片
            cols = sub.col_indices()
            uniq = torch.unique(cols)
            remap = torch.searchsorted(uniq, cols)
            Ab = torch.sparse_csr_tensor(
                sub.crow_indices(),
                remap, sub.values(),
                size=(r1 - r0, uniq.shape[0]), device=x.device)
            xb = x[uniq]
            h = F.relu(Ab @ (xb @ self.w1))
            outs.append(Ab @ (h @ self.w2))
        return torch.cat(outs, 0)


def test_backward():
    print("--- CSR spmm backward ---")
    N, D, k, H = 3000, 12, 5, 16
    A = make_csr(N, k)
    A_t = to_torch_csr(A, "cuda")
    x = torch.rand(N, D, device="cuda")
    y = torch.randint(0, 2, (N,), device="cuda")
    mask = torch.rand(N, device="cuda") < 0.2
    m = GC(D, H).cuda()
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    t0 = time.perf_counter()
    for _ in range(20):
        opt.zero_grad()
        logits = m.full(x, A_t)
        loss = F.cross_entropy(logits[mask], y[mask])
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    print(f"  20 步训练 (GPU CSR): {time.perf_counter()-t0:.2f}s, loss={loss.item():.4f}")


def build_blocks_scipy(A, bs, device):
    """在 scipy 侧按行分块 + 邻域扩展, 构造每块的 CSR tensor (缓存用)."""
    blocks = []
    N = A.shape[0]
    for r0 in range(0, N, bs):
        r1 = min(r0 + bs, N)
        sub = A[r0:r1]  # scipy 行切片
        uniq = np.unique(sub.indices)
        remap = np.searchsorted(uniq, sub.indices).astype(np.int64)
        blocks.append((
            torch.from_numpy(uniq).to(device),
            torch.sparse_csr_tensor(
                torch.from_numpy(sub.indptr.astype(np.int64)).to(device),
                torch.from_numpy(remap).to(device),
                torch.from_numpy(sub.data.astype(np.float32)).to(device),
                size=(r1 - r0, len(uniq)), device=device),
        ))
    return blocks


def blocked_via_scipy(x, blocks, w1, w2):
    outs = []
    for uniq, Ab in blocks:
        h = F.relu(Ab @ (x[uniq] @ w1))
        outs.append(Ab @ (h @ w2))
    return torch.cat(outs, 0)


def test_block_correctness():
    print("--- 分块+邻域扩展 vs 全批量 ---")
    N, D, k, H = 64, 8, 4, 16
    A = make_csr(N, k)
    A_t = to_torch_csr(A, "cpu")
    blocks = build_blocks_scipy(A, 7, "cpu")
    x = torch.rand(N, D)
    m = GC(D, H)
    m.eval()
    with torch.no_grad():
        full = m.full(x, A_t)
        blk = blocked_via_scipy(x, blocks, m.w1, m.w2)
    err = (full - blk).abs().max().item()
    print(f"  eval 模式 max err = {err:.2e} (应为 0)")
    # 训练模式 (验证梯度流)
    m3 = GC(D, H)
    logits_b = blocked_via_scipy(x, blocks, m3.w1, m3.w2)
    logits_b.sum().backward()
    print(f"  scipy-block 反向传播: w1.grad 范数={m3.w1.grad.norm().item():.4f}")


if __name__ == "__main__":
    test_backward()
    test_block_correctness()
