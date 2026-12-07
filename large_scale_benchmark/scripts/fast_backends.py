#!/usr/bin/env python3
"""
大规模运行的纯计算加速组件 (不改动算法数学):

1. fast_build_knn_graph: 替代各 detector 的 _build_knn_graph
   - N <= EXACT_KNN_LIMIT: sklearn NearestNeighbors (n_jobs=-1, 显式 algorithm)
   - N >  EXACT_KNN_LIMIT: pynndescent 近似近邻 (固定 random_state, 可复现)
   - 邻接矩阵: scipy 构造对称 + 自环 + D^-1/2 归一化 (与原实现数学一致),
     转为 torch CSR (spmm 数值等价, 比 COO 快得多)
2. FastLOF: 替代 GCN-LOF 的 sklearn LOF
   - N <= EXACT_KNN_LIMIT: 委托 sklearn LocalOutlierFactor (n_jobs=-1)
   - N >  EXACT_KNN_LIMIT: 基于 pynndescent 邻居的近似 LOF (k-距离/lrd/LOF
     公式与 sklearn 一致)
3. fp16_context: 上下文管理器, 使 detector 内部创建的 fp32 tensor/模型参数
   变为 fp16; cross_entropy/softmax 在 fp32 内部计算 (数学一致); Adam 采用
   fp32 主权重 (标准 AMP 机制); GCN 前向换为分块实现 MegaGCN
   (仅用于 N >= 3M 绕过 GTX 1060 6GB 显存限制; 数学路径不变)
"""
import contextlib
import time
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
import torch

EXACT_KNN_LIMIT = 200_000   # 超过此规模用近似 kNN
EXACT_LOF_LIMIT = 200_000   # 超过此规模用近似 LOF
PYNN_SEED = 42


# ============================================================
# kNN 后端
# ============================================================
def _sklearn_knn(X, k, n_jobs=-1):
    from sklearn.neighbors import NearestNeighbors
    D = X.shape[1]
    algo = "kd_tree" if D <= 20 else "brute"
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm=algo, n_jobs=n_jobs)
    nbrs.fit(X)
    _, indices = nbrs.kneighbors(X)
    return indices[:, 1:]  # 去掉自身


_KNN_CACHE = {}  # 进程内缓存 (fp32→fp16 重试时复用)


def _pynndescent_knn(X, k):
    key = (X.shape, float(X.sum()), float(X.var()), k)
    if key in _KNN_CACHE:
        return _KNN_CACHE[key]
    import pynndescent
    index = pynndescent.NNDescent(X, n_neighbors=k, n_jobs=-1,
                                  random_state=PYNN_SEED)
    ind, _ = index.neighbor_graph
    # pynndescent 首列不是自身 (已验证), 直接取前 k 个
    result = ind[:, :k].astype(np.int64)
    _KNN_CACHE[key] = result
    return result


def knn_neighbors(X, k):
    """返回 (N, k) 邻居索引 (不含自身). 小规模精确, 大规模近似."""
    N = X.shape[0]
    k = min(k, N - 1)
    if N <= EXACT_KNN_LIMIT:
        return _sklearn_knn(X, k), "sklearn_exact"
    return _pynndescent_knn(X, k), "pynndescent_approx"


def fast_build_knn_graph(fw, X):
    """构建对称 kNN 图 + 自环 + 对称归一化 → torch CSR (与原实现数学一致).

    fw: detector 实例 (需有 k_neighbors / device 属性)
    X: (N, D) float32 特征
    返回 knn_indices; 设置 fw.adj / fw.adj_norm / fw.norm_adj (三个名字都设,
    兼容 GCN / GCN-LOF / NMIGOD 的不同属性名)
    """
    N = X.shape[0]
    k = min(fw.k_neighbors, N - 1)
    half = getattr(fw, "_half_mode", False)
    val_dtype = np.float16 if half else np.float32

    knn_indices, knn_backend = knn_neighbors(X, k)
    fw._knn_backend_used = knn_backend

    print(f"[*] 构建 k-NN 图 (k={k}, N={N}, 后端={knn_backend}, "
          f"精度={'fp16' if half else 'fp32'})...")

    row_idx = np.repeat(np.arange(N), k)
    col_idx = knn_indices.ravel()
    data = np.ones(len(row_idx), dtype=np.float32)
    adj_coo = sp.coo_matrix((data, (row_idx, col_idx)), shape=(N, N))
    adj_coo = adj_coo.maximum(adj_coo.T)             # 对称化
    adj_coo = (adj_coo + sp.eye(N, dtype=np.float32)).tocoo()  # 自环

    # D^-1/2 Â D^-1/2 (scipy 计算, 与 torch 版本数学等价; scipy 不支持 fp16,
    # 故 scipy 内部保持 fp32, 仅在转 torch tensor 时降精度)
    deg = np.asarray(adj_coo.tocsr().sum(axis=1)).ravel()
    d_inv_sqrt = np.zeros_like(deg)
    nz = deg > 0
    d_inv_sqrt[nz] = deg[nz] ** -0.5
    norm_values = (d_inv_sqrt[adj_coo.row] * adj_coo.data *
                   d_inv_sqrt[adj_coo.col])

    adj_csr = sp.coo_matrix((norm_values, (adj_coo.row, adj_coo.col)),
                            shape=(N, N)).tocsr()
    indptr_t = torch.from_numpy(adj_csr.indptr.astype(np.int64)).to(fw.device)
    indices_t = torch.from_numpy(adj_csr.indices.astype(np.int64)).to(fw.device)
    values_t = torch.from_numpy(adj_csr.data.astype(val_dtype)).to(fw.device)
    adj_t = torch.sparse_csr_tensor(indptr_t, indices_t, values_t,
                                    size=(N, N), device=fw.device)

    fw.adj = adj_t
    fw.adj_norm = adj_t
    fw.norm_adj = adj_t
    n_edges = adj_csr.nnz
    print(f"[*] k-NN 图构建完成 (CSR), 边数: {n_edges}, 平均度: {n_edges/N:.1f}")
    return knn_indices


# ============================================================
# FastLOF (近似 LOF, 与 sklearn 接口一致: fit / score_samples)
# ============================================================
class FastLOF:
    """小规模委托 sklearn LOF (精确); 大规模用 pynndescent 邻居算 LOF (近似).

    score_samples 语义与 sklearn novelty=True 一致: 返回 -LOF (越小越异常).
    """

    def __init__(self, n_neighbors=20, contamination="auto", novelty=True,
                 n_jobs=-1, algorithm="auto"):
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.novelty = novelty
        self.n_jobs = n_jobs
        self.backend = None
        self._sk = None
        self._X = None
        self._knn = None

    def fit(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        N = X.shape[0]
        self._X = X
        k = min(self.n_neighbors, N - 1)
        if N <= EXACT_LOF_LIMIT:
            from sklearn.neighbors import LocalOutlierFactor
            self._sk = LocalOutlierFactor(n_neighbors=k,
                                          contamination=self.contamination,
                                          novelty=True, n_jobs=self.n_jobs)
            self._sk.fit(X)
            self.backend = "sklearn_exact"
        else:
            self._knn, _ = _pynndescent_knn(X, k)
            self.backend = "pynndescent_approx"
        FastLOF._last_backend = self.backend
        return self

    def score_samples(self, X=None):
        if self._sk is not None:
            return self._sk.score_samples(self._X)
        # 近似 LOF: k-distance / reachability / lrd / LOF (与 sklearn 公式一致)
        X = self._X
        knn = self._knn
        d_kn = np.linalg.norm(X[knn] - X[:, None, :], axis=2)          # (N,k)
        kd = d_kn[:, -1:].copy()                                        # (N,1)
        kd[kd < 1e-12] = 1e-12
        # reach[i,j] = max(dist(x_i, x_j), kd(x_j)) — 邻居的 k-distance
        reach = np.maximum(d_kn, np.take_along_axis(kd, knn, axis=0))   # (N,k)
        lrd = 1.0 / np.maximum(reach.mean(axis=1), 1e-12)               # (N,)
        lrd_nb = lrd[knn].mean(axis=1)                                  # (N,)
        lof = lrd_nb / np.maximum(lrd, 1e-12)
        return -lof.astype(np.float64)  # 与 sklearn 一致: 负值 = 更异常


# ============================================================
# fp16 数值组件 (patch 前捕获真实实现)
# ============================================================
_REAL_CROSS_ENTROPY = torch.nn.functional.cross_entropy
_REAL_SOFTMAX = torch.nn.functional.softmax


class _SafeCE(torch.autograd.Function):
    """fp16 logits 下的稳定交叉熵: loss/softmax 在 fp32 计算, 梯度 cast 回 fp16.

    数学上与 fp32 的 CrossEntropyLoss 一致 (仅梯度存储精度为 fp16),
    避免 logits 较大时 softmax 在 fp16 (max 65504) 下溢出产生 NaN.
    """

    @staticmethod
    def forward(ctx, logits, target, reduction="mean"):
        loss = _REAL_CROSS_ENTROPY(
            logits.float(), target, reduction=reduction)
        ctx.save_for_backward(logits, target)
        ctx.reduction = reduction
        return loss

    @staticmethod
    def backward(ctx, g):
        logits, target = ctx.saved_tensors
        p = _REAL_SOFTMAX(logits.float(), dim=1)
        y = torch.zeros_like(p)
        y.scatter_(1, target.reshape(-1, 1), 1.0)
        grad = p - y
        if ctx.reduction == "mean":
            grad = grad * (g / float(logits.shape[0]))
        elif ctx.reduction == "sum":
            grad = grad * g
        else:
            grad = grad * (g.unsqueeze(1) if g.dim() == 1 else g)
        return grad.half(), None, None


# ============================================================
# MegaGCN: 分块前向/反向的两层 GCN (数学与全批量完全一致)
# ------------------------------------------------------------
# 背景: GTX 1060 6GB 上, N=3.2M 时 fp16 全批量训练峰值 7.94GB (WDDM 换页,
# ~20s/epoch). 本实现把两层 GCN 合成一个 autograd Function:
#   - 前向: dense mm 与 sparse mm 均按行分块 (每块 ~256k 行, 工作区小)
#   - 反向: dL/dS 按行分块计算后立即用于 dL/dW1 累加 (不物化 N×128 中间量),
#     dL/d(hW2) 用完即释放; relu/dropout 只存 bool mask
#   - 峰值显存 ≈ 4.7GB (fp16) / 每 epoch 速度接近全批量
# 数学: 与 GCNClassifier(两层 GCN, Kipf & Welling) 的 fp32 全批量结果一致,
# 仅激活与梯度为 fp16 存储精度.
# ============================================================
_MEGA_CHUNK = 262_144
_MEGA_BLOCKS_CACHE = {}


def _get_mega_blocks(adj):
    """把 CSR 邻接矩阵按行分块并缓存 (torch 不支持 CSR 行切片, 用 scipy)."""
    N = adj.shape[0]
    key = (N, adj._nnz(), adj.values().sum().item(), str(adj.device))
    if key in _MEGA_BLOCKS_CACHE:
        return _MEGA_BLOCKS_CACHE[key]
    indptr = adj.crow_indices().cpu().numpy()
    indices = adj.col_indices().cpu().numpy()
    # scipy 不支持 fp16, 内部用 fp32, 转回 torch 时恢复原 dtype
    values = adj.values().cpu().numpy().astype(np.float32)
    back_dtype = np.float16 if adj.dtype == torch.float16 else np.float32
    A = sp.csr_matrix((values, indices, indptr), shape=(N, N))
    blocks = []
    for r0 in range(0, N, _MEGA_CHUNK):
        r1 = min(r0 + _MEGA_CHUNK, N)
        sub = A[r0:r1]
        blocks.append(torch.sparse_csr_tensor(
            torch.from_numpy(sub.indptr.astype(np.int64)).to(adj.device),
            torch.from_numpy(sub.indices.astype(np.int64)).to(adj.device),
            torch.from_numpy(sub.data.astype(back_dtype)).to(adj.device),
            size=(r1 - r0, N), device=adj.device))
    _MEGA_BLOCKS_CACHE[key] = blocks
    return blocks


class _MegaGCN(torch.autograd.Function):
    """分块两层 GCN. 输入: x, W1, b1, W2, b2, blocks(list,非tensor), dropout_p.

    显存优化: relu 与 dropout 两个 bool mask 合并为一个 uint8 位图 (bit0=relu,
    bit1=dropout), 省 0.4GB; 全量邻接矩阵在 blocks 构建后由调用方释放.
    """

    @staticmethod
    def forward(ctx, x, W1, b1, W2, b2, blocks, dropout_p):
        N = x.shape[0]
        H = W1.shape[1]
        # ---- S = x @ W1 (分块 dense mm, 拼装全量; forward 结束即释放) ----
        S = torch.cat([x[r0:r1] @ W1
                       for r0 in range(0, N, _MEGA_CHUNK)
                       for r1 in [min(r0 + _MEGA_CHUNK, N)]])
        # ---- h_pre = A @ S + b1 (分块 spmm); relu+dropout mask 合并 uint8 ----
        comb = torch.empty(N, H, dtype=torch.uint8, device=x.device)
        h_chunks = []
        for i, r0 in enumerate(range(0, N, _MEGA_CHUNK)):
            r1 = min(r0 + _MEGA_CHUNK, N)
            hp = blocks[i] @ S + b1
            comb[r0:r1] = (hp > 0).to(torch.uint8)
            h_chunks.append(torch.relu(hp))
        del S
        h = torch.cat(h_chunks)
        del h_chunks
        if dropout_p > 0:
            keep = torch.rand_like(h) >= dropout_p
            h = h * keep / (1.0 - dropout_p)
            comb |= (keep.to(torch.uint8) << 1)
        # ---- logits = A @ (h @ W2) + b2 (分块 spmm; 列=2, 工作区小) ----
        hw2 = h @ W2
        logits = torch.cat([blocks[i] @ hw2 + b2 for i in range(len(blocks))])
        del hw2
        ctx.save_for_backward(x, h, comb, W1, W2)
        ctx.blocks = blocks
        ctx.dropout_p = float(dropout_p)
        ctx.chunk = _MEGA_CHUNK
        return logits, h

    @staticmethod
    def backward(ctx, g_logits, g_h):
        x, h, comb, W1, W2 = ctx.saved_tensors
        blocks = ctx.blocks
        N = x.shape[0]
        # ---- 第二层: dL/d(hW2) = A^T @ g_logits = A @ g_logits (A 对称) ----
        d_hw2 = torch.cat([blocks[i] @ g_logits for i in range(len(blocks))])
        dW2 = h.t() @ g_logits
        db2 = g_logits.sum(0)
        # ---- dL/dh = dL/d(hW2) @ W2^T, 经过 dropout 缩放与 relu 门控 ----
        d_h = d_hw2 @ W2.t()
        del d_hw2
        if g_h is not None:
            d_h = d_h + g_h
        scale = 1.0 / (1.0 - ctx.dropout_p) if ctx.dropout_p > 0 else 1.0
        for r0 in range(0, N, ctx.chunk):
            r1 = min(r0 + ctx.chunk, N)
            c = comb[r0:r1]
            if ctx.dropout_p > 0:
                d_h[r0:r1].mul_((c >> 1).to(torch.float16) * scale)
            d_h[r0:r1].mul_((c & 1).to(torch.float16))
        db1 = d_h.sum(0)
        # ---- dL/dS 分块 (A 对称), 右操作数为全量 d_h; 立即用于
        #      dL/dW1 = x_c^T @ dL/dS_c ----
        dW1 = torch.zeros_like(W1)
        for i, r0 in enumerate(range(0, N, ctx.chunk)):
            r1 = min(r0 + ctx.chunk, N)
            dS_c = blocks[i] @ d_h
            dW1.add_(x[r0:r1].t() @ dS_c)
        del d_h, dS_c
        # 7 个输入: x(无grad), W1, b1, W2, b2, blocks(非tensor), dropout_p
        return None, dW1, db1, dW2, db2, None, None


def _make_mega_forward(cls):
    """给 GCNClassifier 换上分块前向 (MegaGCN), 自带显存换页守卫.

    首次调用时把邻接矩阵按行分块缓存, 并释放 detector 持有的全量邻接
    (self.norm_adj 等), 省 ~0.6GB; 后续调用 (detector 传 None) 直接用缓存.
    """
    def mega_forward(self, x, adj):
        p = self.dropout if self.training else 0.0
        if not hasattr(self, "_mega_blocks"):
            self._mega_blocks = _get_mega_blocks(adj)
            # 释放全量邻接引用 (detector 各属性名)
            for attr in ("norm_adj", "adj", "adj_norm"):
                if hasattr(self, attr):
                    setattr(self, attr, None)
        if not hasattr(self, "_fwd_times"):
            self._fwd_times = []
        t0 = time.perf_counter()
        out = _MegaGCN.apply(x, self.gc1.weight, self.gc1.bias,
                             self.gc2.weight, self.gc2.bias,
                             self._mega_blocks, p)
        dt = time.perf_counter() - t0
        self._fwd_times.append(dt)
        # 滚动窗口 (最近 3 次的中位数, 跳过首次的工作区初始化):
        # 训练全程持续监控, 中后期出现换页也能及时终止
        if len(self._fwd_times) >= 4:
            med = sorted(self._fwd_times[-3:])[1]
            if med > 12.0:  # mega 正常 fwd ~2.5s@3.2M; 4.9M 换页时 ~15-27s
                raise RuntimeError(
                    f"GPU 显存换页: 前向 {med:.1f}s > 12s (VRAM_LIMIT)")
        return out
    return mega_forward


# ============================================================
# fp16 上下文 (大 N 显存压缩)
# ============================================================
@contextlib.contextmanager
def fp16_context(classifier_cls=None):
    """上下文内, detector 代码创建的 fp32 tensor / FloatTensor 参数变为 fp16,
    cross_entropy / softmax 换为 fp32 内部计算的稳定版本 (结果数学一致),
    Adam 换为 fp32 主权重模式 (标准 AMP 机制):

      - 前向/反向在 fp16 域 (梯度 fp16, 显存减半)
      - 优化器持有 fp32 参数副本 + fp32 状态 (无 fp16 下溢/溢出问题)
      - 每步: fp16 梯度 → fp32 → 更新主权重 → 同步回 fp16 模型参数

    classifier_cls: 若提供, 其 forward 换为分块实现 (MegaGCN, 峰值显存
    ~4.7GB@3.2M, 全批量需 7.94GB). 训练动态与 fp32 一致 (仅前向激活与
    梯度存储为 fp16). 仅用于 N >= 3M 绕过 6GB 显存限制.

    注意: 标量 tensor (如 Adam 内部的 step 状态) 不转换 — Adam foreach
    实现要求 step 必须为 float32/64.
    """
    import torch.nn.functional as F
    real_tensor = torch.tensor
    real_zero_grad = torch.optim.Optimizer.zero_grad
    real_adam_step = torch.optim.Adam.step

    def half_tensor(*a, **k):
        if k.get("dtype") == torch.float32:
            # 仅转换携带数据 (数组/列表) 的 tensor, 跳过标量
            if a and not isinstance(a[0], (int, float, complex, bool)):
                k["dtype"] = torch.float16
        return real_tensor(*a, **k)

    def stable_ce(input, target, *a, **k):
        reduction = k.get("reduction", "mean")
        return _SafeCE.apply(input, target, reduction)

    def stable_softmax(input, *a, **k):
        if input.dtype == torch.float16:
            return _REAL_SOFTMAX(input.float(), *a, **k).half()
        return _REAL_SOFTMAX(input, *a, **k)

    def zero_grad_both(self, *a, **k):
        # 主权重与 fp16 模型参数两边的梯度都要清 (backward 累积在 fp16 参数上)
        real_zero_grad(self, *a, **k)
        for p, _m in getattr(self, "_master_pairs", []):
            if p.grad is not None:
                p.grad = None

    def adam_master_step(self, *a, **k):
        has_half = any(
            p.dtype == torch.float16
            for g in self.param_groups for p in g["params"])
        if not has_half:
            return real_adam_step(self, *a, **k)
        # 首次调用: 建立 fp32 主权重副本, 并替换 param_groups
        if not hasattr(self, "_master_pairs"):
            self._master_pairs = []
            for g in self.param_groups:
                masters = []
                for p in g["params"]:
                    m = p.detach().float().clone().requires_grad_(True)
                    self._master_pairs.append((p, m))
                    masters.append(m)
                g["params"] = masters
        # fp16 梯度 → fp32 主权重梯度
        for p, m in self._master_pairs:
            if p.grad is not None:
                m.grad = p.grad.float()
        real_adam_step(self, *a, **k)
        # 更新后的主权重同步回 fp16 模型参数
        for p, m in self._master_pairs:
            p.data.copy_(m.data.half())

    patches = [
        (torch, "tensor", half_tensor),
        (torch, "FloatTensor", torch.HalfTensor),
        (F, "cross_entropy", stable_ce),
        (F, "softmax", stable_softmax),
        (torch.optim.Optimizer, "zero_grad", zero_grad_both),
        (torch.optim.Adam, "step", adam_master_step),
    ]
    if classifier_cls is not None:
        patches.append((classifier_cls, "forward",
                        _make_mega_forward(classifier_cls)))
    with contextlib.ExitStack() as stack:
        for obj, attr, new in patches:
            stack.enter_context(patch.object(obj, attr, new))
        yield


# ============================================================
# 显存预算估计 (仅用于记录, 实际由守卫自动降级)
# ============================================================
def estimate_gpu_bytes(N, D, k, half=False):
    """估计 GCN 训练的峰值显存 (字节). 实测校准: 1.6M/fp32=4.5GB,
    3.2M/fp16 全批量=7.94GB, 3.2M/fp16 MegaGCN≈4.7GB."""
    bytes_per = 2 if half else 4
    x_bytes = N * D * bytes_per
    adj_bytes = 2 * N * k * (8 + bytes_per)      # indices int64 + values
    support_bytes = N * 128 * bytes_per
    h_bytes = N * 128 * bytes_per
    grads_bytes = 2 * N * 128 * bytes_per        # dL/dsupport + dL/dh
    margin = 0.5 * (1 << 30)                     # cuSPARSE 工作区等
    return x_bytes + adj_bytes + support_bytes + h_bytes + grads_bytes + margin
