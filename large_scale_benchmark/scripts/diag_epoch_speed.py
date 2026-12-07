#!/usr/bin/env python3
"""诊断: 真实数据 3.2M 下 MegaGCN fp16 的单 epoch 训练速度与显存."""
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

from fast_backends import fp16_context, _MegaGCN, _get_mega_blocks, \
    fast_build_knn_graph

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent


class FakeFW:
    k_neighbors = 10
    device = torch.device("cuda")
    _half_mode = True


def main():
    t0 = time.time()
    df = pd.read_csv(ROOT / "data" / "kddcup99" / "n3200000.csv")
    y = (df["label"] == 1).values.astype(int)
    feat = df.drop(columns=["label"])
    num = feat.select_dtypes("number")
    cat = feat.select_dtypes("object")
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    Xnum = StandardScaler().fit_transform(num)
    Xcat = OneHotEncoder(sparse_output=False).fit_transform(cat)
    X = np.hstack([Xnum, Xcat]).astype(np.float32)
    N, D = X.shape
    print(f"preprocess: {time.time()-t0:.0f}s, X={X.shape}")

    fw = FakeFW()
    t1 = time.time()
    knn = fast_build_knn_graph(fw, X)
    print(f"kNN graph: {time.time()-t1:.0f}s")
    At = fw.norm_adj
    blocks = _get_mega_blocks(At)
    del At, fw, knn

    torch.manual_seed(42)
    H = 128
    w1 = torch.nn.Parameter(torch.empty(D, H, dtype=torch.float16, device="cuda"))
    torch.nn.init.xavier_uniform_(w1)
    b1 = torch.nn.Parameter(torch.zeros(H, dtype=torch.float16, device="cuda"))
    w2 = torch.nn.Parameter(torch.empty(H, 2, dtype=torch.float16, device="cuda"))
    torch.nn.init.xavier_uniform_(w2)
    b2 = torch.nn.Parameter(torch.zeros(2, dtype=torch.float16, device="cuda"))
    mask = torch.tensor(np.random.default_rng(42).random(N) < 0.15,
                        device="cuda")
    yt = torch.tensor(y, dtype=torch.long, device="cuda")
    del df

    with fp16_context():
        # xt 需在 fp16_context 内创建 (dtype=torch.float32 → fp16)
        xt = torch.tensor(X, dtype=torch.float32, device="cuda")
        del X
        opt = torch.optim.Adam([w1, b1, w2, b2], lr=0.01, weight_decay=5e-4)
        for e in range(10):
            t = time.perf_counter()
            opt.zero_grad()
            logits, _ = _MegaGCN.apply(xt, w1, b1, w2, b2, blocks, 0.5)
            loss = torch.nn.functional.cross_entropy(logits[mask], yt[mask])
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
            print(f"epoch {e+1}: {dt:.2f}s, "
                  f"gpu={torch.cuda.max_memory_allocated()/1e9:.2f}GB")


if __name__ == "__main__":
    main()
