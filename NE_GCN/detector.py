"""
NE-GCN — Neighborhood-Enhanced Graph Convolution
=========================================================================
三阶段框架 (Section 3, Algorithm 1-3):

  Stage 1 邻域系统构造 (Section 3.1 / Alg. 1):
     数值属性: min-max 归一化, 参考半径 σ_a = std,
               自适应半径 ε_a = σ_a / (1 + ρ_a), ρ_a 由连通分量信息熵定义
     分类属性: 邻域 N_a(x) = 同取值对象集合

  Stage 2 邻域熵特征增强与 NMI 图权重:
     对象邻域信息熵 NE(x) = -Σ_a (|N_a(x)|/N) log₂(|N_a(x)|/N)
     → min-max 归一化后拼接为增强特征 X' = [X ‖ NE(x)]
     → 在 X' 上按 HEOM 距离求每个对象的 k 个最近邻 K(x)
     → 仅对 kNN 对计算 NMI(x,y) (单属性求和), 归一化权重
        w_xy = NMI(x,y)/sqrt(NE(x)·NE(y))

  Stage 3 GCN 检测:
     GCN 骨干图 = X' 上 HEOM 距离 (Eq. 6-7) 的 kNN 候选边, 经 NMI 权重复核
     (w_xy ≤ 0 的边剔除, 保留边以 w_xy 为边权, 孤立点保留各自最优边),
     对称化 + 权重 1 自环 + D^{-1/2}ÂD^{-1/2}
     两层 GCN (1 个隐藏层, softmax), masked CE 半监督训练
     最终分数 S(x) = P(异常 | x), 不计算独立 NMI 异常分数

核心流程:
  preprocess_data → train_model (邻域统计 → NE 增强 → NMI 加权图 → GCN 训练)
  → get_anomaly_scores (GCN 异常类概率) → optimize_threshold
  → calculate_metrics_and_topk → save_results

消融开关 (默认值 = 论文完整方法):
  use_ne_augment=False → 不使用 NE(x) 特征增强 (X' = X)
  use_adaptive_radius=False → 固定半径 ε_a = σ_a
"""

import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


MODES = ("original", "retain025", "retain050", "retain075",
         "entropy_gate", "multiscale", "multiscale_retain050")


def retain_self(operator, retention):
    """Symmetric incident-message attenuation plus explicit diagonal retention."""
    operator = operator.coalesce()
    r = torch.as_tensor(retention, dtype=operator.dtype, device=operator.device)
    if r.ndim == 0:
        r = r.expand(operator.shape[0])
    if r.shape != (operator.shape[0],) or not torch.isfinite(r).all() or (r < 0).any() or (r >= 1).any():
        raise ValueError("retention must have one finite value in [0, 1) per node")
    indices = operator.indices()
    scale = (1 - r).sqrt()
    values = operator.values() * scale[indices[0]] * scale[indices[1]]
    diagonal = torch.arange(operator.shape[0], device=operator.device)
    return torch.sparse_coo_tensor(
        torch.cat([indices, torch.stack([diagonal, diagonal])], dim=1),
        torch.cat([values, r]), operator.shape, device=operator.device).coalesce()


FIXED_RETENTION = {"retain025": .25, "retain050": .5, "retain075": .75}


# ============================================================
# 标准图卷积层 (Kipf & Welling, ICLR 2017)
# ============================================================
class GraphConvolution(nn.Module):
    """单层图卷积: H' = D^{-1/2} Â D^{-1/2} H W"""

    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj_norm):
        support = torch.mm(x, self.weight)
        output = torch.mm(adj_norm, support)
        if self.bias is not None:
            output = output + self.bias
        return output


class GCNClassifier(nn.Module):
    """
    两层 GCN = 1 个隐藏层 (GCN-LOF 同款架构, 论文 Eq. 2-3):
      Input → GCN Layer 1 (d → h1) → ReLU → Dropout(0.5)
            → GCN Layer 2 (h1 → 2) → softmax → (P(正常), P(异常))
    """

    def __init__(self, in_features, hidden1=128, hidden2=128, dropout=0.5):
        super(GCNClassifier, self).__init__()
        # hidden2 参数仅为向后兼容保留, 两层 GCN 只有一个隐藏层
        self.gc1 = GraphConvolution(in_features, hidden1)
        self.gc2 = GraphConvolution(hidden1, 2)
        self.dropout = dropout

    def forward(self, x, adj_norm):
        h = self.gc1(x, adj_norm)
        h = F.relu(h)
        h = F.dropout(h, self.dropout, training=self.training)
        logits = self.gc2(h, adj_norm)
        return logits, h


# ============================================================
# NMIGOD: NMI 验证的 kNN 图 + NE 特征增强 + GCN 检测
# ============================================================
class AnomalyDetectionFramework:
    """
    NMIGOD: NMI 加权 kNN 图 + NE 增强 GCN 半监督检测

    1. 数值属性自适应半径 ε_a = σ_a/(1+ρ_a) (连通分量信息熵), 分类属性同值邻域
    2. NE(x) 对象邻域信息熵 → 特征增强 X' = [X ‖ NE(x)]
    3. X' 上 HEOM 距离 (Eq. 6-7) 的 kNN 候选边 → NMI 权重剪枝 (w_xy > 0,
       孤立点保留最优边) → 以 w_xy 为边权的 NMI 加权邻接作为 GCN 骨干;
       仅对 kNN 对计算 NMI 权重, 不构造独立异常分数
    4. 两层 GCN (softmax) 半监督训练 → s_gcn = P(异常)
    5. 最终分数 S = P_GCN(异常); 不融合对象级 NMI 分数
    """

    def __init__(self, hidden1=128, hidden2=128,
                 epochs=200, lr=0.01, k_neighbors=10,
                 labeled_ratio=0.2, random_state=42,
                 use_adaptive_radius=True, use_ne_augment=True,
                 use_heom_distance=True,
                 prune_nmi_edges=True,
                 categorical_columns=None, early_stopping_patience=None,
                 dropout=0.5, weight_decay=5e-4,
                 radius_mode="adaptive", ne_node_feature=True,
                 ne_candidate_distance=True, edge_weight_mode="association",
                 preserve_nonpositive_edges=False, *, propagation_mode="original"):
        if propagation_mode not in MODES:
            raise ValueError(f"propagation_mode must be one of {MODES}")
        self.propagation_mode = propagation_mode
        self.df_raw = None
        self.df_processed = None
        self.feature_columns = []
        self.target_column = None
        self.anomaly_values = []
        self.y_true = None
        self.scores = None
        self.results_df = None
        self.best_threshold = None
        self.output_folder = "./output"
        self.dataset_configs = []

        self.hidden1 = hidden1
        self.hidden2 = hidden2          # 兼容保留, 两层 GCN 不使用
        self.epochs = epochs
        if early_stopping_patience is not None and early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive")
        self.early_stopping_patience = early_stopping_patience
        self.epochs_trained = 0
        self.best_val_loss = None
        self.lr = lr
        self.k_neighbors = k_neighbors  # 邻居数 k (唯一方法超参数)
        self.dropout = dropout
        self.weight_decay = weight_decay

        self.labeled_ratio = labeled_ratio
        self.random_state = random_state

        # 消融实验标志 (对应论文创新点, 逐一移除)
        self.use_adaptive_radius = use_adaptive_radius  # False → ε=σ (无自适应半径)
        self.use_ne_augment = use_ne_augment  # False → 不拼接 NE(x) 特征
        if radius_mode not in {"adaptive", "sigma", "half_sigma"}:
            raise ValueError("radius_mode must be adaptive, sigma, or half_sigma")
        if edge_weight_mode not in {"association", "uniform"}:
            raise ValueError("edge_weight_mode must be association or uniform")
        self.radius_mode = radius_mode
        self.ne_node_feature = ne_node_feature
        self.ne_candidate_distance = ne_candidate_distance
        self.edge_weight_mode = edge_weight_mode
        self.preserve_nonpositive_edges = preserve_nonpositive_edges
        self.use_heom_distance = use_heom_distance  # False → kNN 距离退回欧氏 one-hot (旧变体)
        self.prune_nmi_edges = prune_nmi_edges  # False → kNN 候选边不做 NMI 剪枝 (旧变体)
        self.categorical_columns = categorical_columns

        self.train_mask = None
        self.val_mask = None
        self.test_mask = None
        self.unlabeled_mask = None
        self.eval_mask = None

        self.num_cols = []
        self.cat_cols = []
        self.X_gcn_np = None
        self.model = None
        self.norm_adj = None
        self.X_gcn_tensor = None
        self.y_tensor = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 邻域结构 (由 _compute_attribute_statistics 填充)
        self._eps_a = None            # 每个数值属性的自适应半径
        self._num_sorted = None       # 每个数值属性的排序值 (searchsorted 用)
        self._cat_codes = None        # (N, D_cat) 分类属性编码
        self._cat_sizes = None        # list: 每个分类属性各取值组的规模

        # 异常分数
        self.s_gcn = None            # GCN 异常类概率
        self.gcn_scores = None       # GCN 异常类概率, 保留旧读取接口
        self.knn_pairs = None        # (ii, jj) 有向 kNN 对, 用于 NMI 权重计算
        self._w_knn = None           # kNN 对上的 NMI 权重 (骨干图剪枝用)

    # ============================================================
    # 交互式输入
    # ============================================================
    def get_user_inputs(self):
        print("=== NMIGOD 异常检测系统初始化 (支持多数据集) ===")
        while True:
            file_paths = input(
                "请输入数据集文件路径 (CSV，多个请用逗号分隔): ").strip()
            paths = [p.strip() for p in file_paths.split(',') if p.strip()]
            if not paths:
                print("未输入有效路径，请重新输入。")
                continue
            valid_paths = [p for p in paths if os.path.exists(p)]
            if not valid_paths:
                print("没有找到有效的CSV文件，请重新输入。")
                continue
            break

        for fp in valid_paths:
            print(f"\n--- 配置数据集: {os.path.basename(fp)} ---")
            df = pd.read_csv(fp)
            print(f"数据集形状：{df.shape}")
            print(f"当前列名：{list(df.columns)}")
            while True:
                target_col = input("请输入作为真实标签的异常列名: ").strip()
                if target_col in df.columns:
                    break
                print("列名不存在，请重新输入。")
            unique_vals = df[target_col].unique()
            print(f"列 '{target_col}' 中的唯一值为：{unique_vals}")
            anomaly_input = input(
                "请输入代表'异常'的值 (多个用逗号分隔): ").strip()
            anomaly_vals = [v.strip() for v in anomaly_input.split(',')] if anomaly_input else []
            out_folder = input(
                "请输入结果保存的文件夹路径 (默认 ./output): ").strip() or "./output"
            os.makedirs(out_folder, exist_ok=True)
            self.dataset_configs.append({
                'file_path': fp, 'df_raw': df,
                'target_column': target_col,
                'anomaly_values': anomaly_vals,
                'output_folder': out_folder,
                'dataset_name': os.path.splitext(os.path.basename(fp))[0]
            })

    # ============================================================
    # 数据预处理
    # ============================================================
    def preprocess_data(self):
        print("\n=== 数据预处理 (NMIGOD) ===")
        self.df_processed = self.df_raw.copy()

        def map_anomaly(val):
            if pd.isna(val):
                return 0
            str_val = str(val).strip()
            return 1 if str_val in self.anomaly_values else 0

        self.y_true = self.df_processed[self.target_column].apply(map_anomaly)

        drop_cols = {self.target_column}
        # 保持 CSV 原始列序 (避免 set 迭代顺序随 PYTHONHASHSEED 变化,
        # 导致跨进程不可复现)
        self.feature_columns = [
            c for c in self.df_processed.columns if c not in drop_cols]
        print(f"用于训练的特征列数量：{len(self.feature_columns)}")

        self.df_original = self.df_processed[self.feature_columns].copy()

        X = self.df_processed[self.feature_columns].copy()
        categorical_columns = set(self.categorical_columns or ())
        unknown_columns = categorical_columns - set(self.feature_columns)
        if unknown_columns:
            raise ValueError(f"Unknown categorical columns: {sorted(unknown_columns)}")
        for col in self.feature_columns:
            if pd.api.types.is_numeric_dtype(X[col]) and col not in categorical_columns:
                X[col] = X[col].fillna(X[col].mean())
            else:
                X[col] = X[col].fillna("Unknown")
        self.df_processed[self.feature_columns] = X

        self.num_cols = [
            c for c in self.feature_columns
            if pd.api.types.is_numeric_dtype(self.df_processed[c])
            and c not in categorical_columns
        ]
        self.cat_cols = [
            c for c in self.feature_columns
            if c not in self.num_cols
        ]
        print(f"数值特征 ({len(self.num_cols)}): {self.num_cols}")
        print(f"分类特征 ({len(self.cat_cols)}): {self.cat_cols}")

        if len(self.num_cols) > 0:
            X_num = self.df_processed[self.num_cols].values.astype(float)
            self.X_num_min = X_num.min(axis=0)
            self.X_num_max = X_num.max(axis=0)
            self.X_num_norm = (
                (X_num - self.X_num_min) /
                (self.X_num_max - self.X_num_min + 1e-8)
            )
        else:
            self.X_num_norm = np.empty((len(self.df_processed), 0))

        if len(self.cat_cols) > 0:
            self.cat_original = self.df_processed[self.cat_cols].values
            X_cat_oh = pd.get_dummies(
                self.df_processed[self.cat_cols], dtype=float).values
        else:
            self.cat_original = np.empty((len(self.df_processed), 0))
            X_cat_oh = np.empty((len(self.df_processed), 0))

        # 保存 one-hot 矩阵 (HEOM 距离中分类属性匹配计数用)
        self.X_cat_oh = X_cat_oh.astype(np.float32)

        self.X_gcn_np = np.hstack([self.X_num_norm, X_cat_oh]).astype(np.float32)
        print(f"特征矩阵维度: {self.X_gcn_np.shape}")

    # ============================================================
    # Step 1-3: 属性级邻域统计 (σ_a, NE_a, ρ_a, ε_a) 与邻域结构
    # ============================================================
    def _compute_attribute_statistics(self):
        """
        数值属性: 参考半径 σ_a = λ·std → 连通分量信息熵 NE(a) → ρ_a
                  → 自适应半径 ε_a = σ_a/(1+ρ_a); 邻域 N_a(x)={y: |f(x,a)-f(y,a)|≤ε_a}
        分类属性: 邻域 N_a(x) = 同取值对象集合
        """
        N = len(self.df_processed)
        D_num = len(self.num_cols)
        D_cat = len(self.cat_cols)
        X_num = self.X_num_norm  # (N, D_num) 已 min-max 归一化

        # ---- 数值属性: σ_a, ρ_a, ε_a (σ_a = std, 无需系数) ----
        sigma_a, eps_a, ne_values = [], [], []
        for a_idx in range(D_num):
            vals = X_num[:, a_idx]
            std_val = np.std(vals)
            if std_val <= 0:
                std_val = 1e-6
            sigma = std_val
            sigma_a.append(sigma)

            # 排序后 gap > σ 为断点 → 连通分量 → 划分信息熵 NE(a)
            sorted_vals = np.sort(vals)
            gaps = np.diff(sorted_vals)
            breaks = np.where(gaps > sigma)[0] + 1
            bounds = np.concatenate([[0], breaks, [N]])
            sizes = np.diff(bounds)
            ne_val = -np.sum((sizes / N) * np.log2((sizes / N) + 1e-12))
            ne_values.append(ne_val)

            log_N = np.log2(N)
            rho = 1.0 - ne_val / log_N if log_N > 0 else 1.0
            rho = float(np.clip(rho, 0.0, 1.0))
            if self.radius_mode == "sigma" or not self.use_adaptive_radius:
                rho = 0.0  # 消融: 固定半径 ε_a = σ_a
            elif self.radius_mode == "half_sigma":
                rho = 1.0  # 对照: 固定半径 ε_a = σ_a / 2
            eps_a.append(sigma / (1.0 + rho))

        self._eps_a = eps_a
        self._num_sorted = [np.sort(X_num[:, a]) for a in range(D_num)]

        # ---- 分类属性: 编码 + 各组规模 ----
        if D_cat > 0:
            cat_codes = np.zeros((N, D_cat), dtype=np.int64)
            cat_sizes = []
            for i, col_name in enumerate(self.cat_cols):
                _, inverse = np.unique(
                    self.df_processed[col_name].values, return_inverse=True)
                cat_codes[:, i] = inverse
                cat_sizes.append(np.bincount(inverse))
            self._cat_codes = cat_codes
            self._cat_sizes = cat_sizes
        else:
            self._cat_codes = np.zeros((N, 0), dtype=np.int64)
            self._cat_sizes = []

        print(f"[*] 邻域统计完成: 数值 ε_a={['%.4f' % e for e in eps_a]}, "
              f"分类属性 {D_cat} 个")
        print(f"    平均 NE(a)={np.mean(ne_values) if ne_values else 0:.4f}, "
              f"平均 σ={np.mean(sigma_a) if sigma_a else 0:.4f}")

    # ============================================================
    # 每个对象在每个属性上的邻域大小 |N_a(x)| 与对象邻域熵 NE(x)
    # ============================================================
    def _compute_neighborhood_entropy(self):
        N = len(self.df_processed)
        D_num = len(self.num_cols)
        D_cat = len(self.cat_cols)
        D = D_num + D_cat

        counts = np.zeros((N, D), dtype=np.float64)

        # 数值属性: searchsorted 统计半径邻域 (含自身)
        for a_idx in range(D_num):
            vals = self.X_num_norm[:, a_idx]
            sv = self._num_sorted[a_idx]
            eps = self._eps_a[a_idx]
            lo = np.searchsorted(sv, vals - eps, side='left')
            hi = np.searchsorted(sv, vals + eps, side='right')
            counts[:, a_idx] = (hi - lo).astype(np.float64)

        # 分类属性: 同值组规模
        for c_idx in range(D_cat):
            sizes = self._cat_sizes[c_idx]
            counts[:, D_num + c_idx] = sizes[self._cat_codes[:, c_idx]]

        # NE(x) = -Σ_a (|N_a(x)|/N) log₂(|N_a(x)|/N)
        p = counts / N
        ne_x = -np.sum(p * np.log2(p + 1e-12), axis=1)

        return counts, ne_x

    # ============================================================
    # 对象对 NMI 权重: w_xy = NMI(x,y) / sqrt(NE(x)·NE(y)) (向量化)
    # ============================================================
    def _nmi_pair_weights(self, ii, jj, counts, ne_x):
        """
        NMI(x,y) = Σ_a (I_a/N) log₂(I_a·N / (|N_a(x)|·|N_a(y)|)),  I_a=|N_a(x)∩N_a(y)|
        w_xy     = NMI(x,y) / sqrt(NE(x)·NE(y))   (无阈值, 原始权重直接使用)
        """
        N = len(self.df_processed)
        D_num = len(self.num_cols)
        D_cat = len(self.cat_cols)
        D = D_num + D_cat

        I = np.zeros((len(ii), D), dtype=np.float64)

        # 数值属性交集: I_a = |N_a(x) ∩ N_a(y)| (区间交集计数)
        for a_idx in range(D_num):
            xi = self.X_num_norm[ii, a_idx]
            xj = self.X_num_norm[jj, a_idx]
            eps = self._eps_a[a_idx]
            sv = self._num_sorted[a_idx]
            lo = np.maximum(xi, xj) - eps
            hi = np.minimum(xi, xj) + eps
            lo_c = np.searchsorted(sv, lo, side='left')
            hi_c = np.searchsorted(sv, hi, side='right')
            I[:, a_idx] = np.maximum(hi_c - lo_c, 0).astype(np.float64)

        # 分类属性交集: 同值 → 组规模; 异值 → 0
        for c_idx in range(D_cat):
            a_col = D_num + c_idx
            codes_i = self._cat_codes[ii, c_idx]
            codes_j = self._cat_codes[jj, c_idx]
            same = codes_i == codes_j
            I[same, a_col] = self._cat_sizes[c_idx][codes_i[same]]

        n_i = counts[ii]                         # (n_pairs, D)
        n_j = counts[jj]
        # NMI 项: (I_a/N)·log₂(I_a·N/(n_i·n_j)), I_a=0 → 0
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where((n_i > 0) & (n_j > 0) & (I > 0),
                             (I * N) / (n_i * n_j), 1.0)
            term = (I / N) * np.log2(ratio)
        term[I <= 0] = 0.0
        term[~(np.isfinite(term))] = 0.0
        nmi_pair = term.sum(axis=1)

        # w_xy = NMI / sqrt(NE(x)·NE(y))
        ne_i = ne_x[ii]
        ne_j = ne_x[jj]
        denom = np.sqrt(np.maximum(ne_i * ne_j, 1e-12))
        return nmi_pair / denom

    # ============================================================
    # kNN 图 (论文 Algorithm 3): 增强特征 X' 上 HEOM 距离的有向 kNN 候选对,
    # 经 NMI 权重剪枝 (w_xy > 0) 后保留正边权: max(A, A^T) 对称化 + 自环 +
    # D^{-1/2}ÂD^{-1/2}
    # ============================================================
    def _find_knn_pairs(self, X_aug):
        """返回 X' 上每个对象的有向 kNN 对 (ii, jj) (Alg. 2 的 K(x) 候选)。"""
        if self.use_heom_distance:
            return self._find_knn_pairs_heom(X_aug)
        # 消融: 退回旧版欧氏 kNN (one-hot 特征空间)
        from sklearn.neighbors import NearestNeighbors
        N = X_aug.shape[0]
        k = min(self.k_neighbors, N - 1)
        print(f"[*] [消融] 构建 kNN 图 (k={k}, 欧氏距离, "
              f"X' 维度={X_aug.shape[1]})...")
        nn = NearestNeighbors(n_neighbors=k, metric='euclidean')
        nn.fit(X_aug)
        idx = nn.kneighbors(return_distance=False)  # X=None excludes each query itself
        ii = np.repeat(np.arange(N), idx.shape[1])
        jj = idx.ravel()
        self.knn_pairs = (ii, jj)
        return ii, jj

    def _find_knn_pairs_heom(self, X_aug):
        """
        论文 Eq. (6)-(7) HEOM 距离下的有向 kNN 对:
          HEOM^2(x,y) = Σ_{a∈num} (x_a−y_a)²  (min-max 归一化)
                      + Σ_{a∈cat} 1[f(x,a)≠f(y,a)]   (overlap 0/1)
                      + (NE'(x)−NE'(y))²             (NE 维按数值参与)
        与 one-hot 欧氏不同: 分类不匹配按"属性级别"计 1, 避免 one-hot 维度
        膨胀与等距假象。分块计算 (类别匹配用 one-hot 矩阵乘), 内存 O(N·chunk)。
        """
        from sklearn.metrics.pairwise import euclidean_distances

        N = X_aug.shape[0]
        k = min(self.k_neighbors, N - 1)
        D_num = len(self.num_cols)
        D_cat = self._cat_codes.shape[1]
        ne_col = (X_aug[:, -1] if X_aug.shape[1] > self.X_gcn_np.shape[1]
                  else None)

        if k <= 0:
            print("[!] N 过小, 无法构造 kNN 对")
            self.knn_pairs = (np.array([], dtype=np.int64),
                              np.array([], dtype=np.int64))
            return self.knn_pairs

        if N > getattr(self, "LARGE_KNN_THRESHOLD", 20000):
            # 大规模数据集 (>2 万对象): 可扩展 HEOM kNN 路径
            return self._find_knn_pairs_heom_large(X_aug, N, k, D_num, D_cat,
                                                   ne_col)

        print(f"[*] 构建 kNN 候选对 (k={k}, HEOM 距离 Eq. 6-7, "
              f"数值属性 {D_num} 个, 分类属性 {D_cat} 个)...")

        # 分类属性 one-hot (匹配计数用, 与 preprocess 的 X_cat_oh 一致)
        if D_cat > 0:
            X_oh = self.X_cat_oh
        else:
            X_oh = None

        CHUNK = 2048
        idx = np.empty((N, k), dtype=np.int64)
        X_num = self.X_num_norm.astype(np.float32)
        for s in range(0, N, CHUNK):
            e = min(s + CHUNK, N)
            D2 = np.zeros((e - s, N), dtype=np.float32)
            if D_num > 0:
                D2 += euclidean_distances(
                    X_num[s:e], X_num, squared=True).astype(np.float32)
            if D_cat > 0:
                # 分类属性不匹配数 = D_cat − 逐属性匹配计数
                D2 += (D_cat - (X_oh[s:e] @ X_oh.T)).astype(np.float32)
            if ne_col is not None:
                d = ne_col[s:e, None] - ne_col[None, :]
                D2 += (d * d).astype(np.float32)
            D2[np.arange(e - s), np.arange(s, e)] = np.inf  # 剔除自身
            idx[s:e] = np.argpartition(D2, k, axis=1)[:, :k]

        ii = np.repeat(np.arange(N), k)
        jj = idx.ravel()
        print(f"[*] HEOM kNN 候选对完成: {len(ii)} 条有向边")
        self.knn_pairs = (ii, jj)
        return ii, jj

    def _heom_dist2_pairs(self, ii, jj, ne_col):
        """指定对象对上的精确 HEOM² (Eq. 6-7), 逐属性循环控制内存:
           HEOM² = Σ_{a∈num} (x_a−y_a)² + Σ_{a∈cat} 1[f≠g] + (NE'−NE')²"""
        D2 = np.zeros(len(ii), dtype=np.float32)
        X_num = self.X_num_norm.astype(np.float32)
        for a in range(X_num.shape[1]):
            d = X_num[ii, a] - X_num[jj, a]
            D2 += (d * d).astype(np.float32)
        for c in range(self._cat_codes.shape[1]):
            D2 += (self._cat_codes[ii, c]
                   != self._cat_codes[jj, c]).astype(np.float32)
        if ne_col is not None:
            d = ne_col[ii] - ne_col[jj]
            D2 += (d * d).astype(np.float32)
        return D2

    def _find_knn_pairs_heom_large(self, X_aug, N, k, D_num, D_cat, ne_col):
        """
        大规模 (>2 万对象) 可扩展 HEOM kNN:
          纯数值: kd_tree 欧氏于 [X_num ‖ NE'] (HEOM 等价, 精确);
          二值分类: 缩放 one-hot 后 kd_tree 欧氏距离等于 HEOM, 精确搜索;
          其他情况: 数值 kd_tree 与分类 ball_tree 候选并集 + HEOM 复排。
        候选池可能遗漏全局最近邻, 因此后一种路径是近似搜索。
        """
        from sklearn.neighbors import NearestNeighbors

        print(f"[*] [大规模] HEOM kNN (N={N}, k={k}, 可扩展路径: "
              f"kd_tree/ball_tree 候选 + 精确 HEOM 复排)...")
        cand_mul = getattr(self, "LARGE_KNN_CAND_MULT", 50)
        n_cand = min(int(cand_mul * k), N - 1)
        cand = []
        if D_cat > 0 and all(len(sz) == 2 for sz in self._cat_sizes):
            # A binary one-hot mismatch has squared distance 2; scale by sqrt(2).
            X_exact = np.hstack(
                [self.X_num_norm, self.X_cat_oh / np.sqrt(2.0)] +
                ([ne_col.reshape(-1, 1)] if ne_col is not None else [])
            ).astype(np.float32)
            nbrs = NearestNeighbors(n_neighbors=k,
                                    algorithm="kd_tree", metric="euclidean",
                                    n_jobs=-1)
            nbrs.fit(X_exact)
            idx = nbrs.kneighbors(return_distance=False)
            ii = np.repeat(np.arange(N), idx.shape[1])
            jj = idx.ravel()
            print(f"[*] [大规模] HEOM kNN 完成 (二值分类属性, kd_tree 精确): "
                  f"{len(ii)} 条有向边")
            self.knn_pairs = (ii, jj)
            return ii, jj
        if D_num > 0:
            X_num_ne = (np.hstack([self.X_num_norm,
                                   ne_col.reshape(-1, 1)]).astype(np.float32)
                        if ne_col is not None
                        else self.X_num_norm.astype(np.float32))
            nbrs = NearestNeighbors(n_neighbors=n_cand,
                                    algorithm="kd_tree", metric="euclidean",
                                    n_jobs=-1)
            nbrs.fit(X_num_ne)
            cand.append(nbrs.kneighbors(return_distance=False))
        if D_cat > 0:
            nbrs_c = NearestNeighbors(n_neighbors=n_cand,
                                      algorithm="ball_tree", metric="hamming",
                                      n_jobs=-1)
            nbrs_c.fit(self.X_cat_oh)
            cand.append(nbrs_c.kneighbors(return_distance=False))

        # 候选并集去重, 去掉自身
        idx = np.concatenate(cand, axis=1) if len(cand) > 1 else cand[0]
        idx = np.sort(idx, axis=1)
        dup = np.empty_like(idx, dtype=bool)
        dup[:, 0] = False
        dup[:, 1:] = idx[:, 1:] == idx[:, :-1]
        idx = np.where(dup, -1, idx)
        ii = np.repeat(np.arange(N), idx.shape[1])
        jj = idx.ravel()
        valid = (jj >= 0) & (jj != ii)
        ii, jj = ii[valid], jj[valid]

        # 精确 HEOM² 复排, 每对象取前 k
        d2 = self._heom_dist2_pairs(ii, jj, ne_col)
        order = np.lexsort((d2, ii))           # 按对象分组, 距离升序
        ii_s, jj_s = ii[order], jj[order]
        sizes = np.bincount(ii_s, minlength=N)
        starts = np.concatenate([[0], np.cumsum(sizes)])
        n_keep = np.minimum(sizes, k)
        total = int(n_keep.sum())
        offsets = np.arange(total) - np.repeat(np.cumsum(n_keep) - n_keep,
                                               n_keep)
        take = np.repeat(starts[:-1], n_keep) + offsets
        out_i = np.repeat(np.arange(N), n_keep)
        out_j = jj_s[take]
        print(f"[*] [大规模] HEOM kNN 完成: {len(out_i)} 条有向边 "
              f"(候选 {len(ii)}, 每对象保留 {k})")
        self.knn_pairs = (out_i, out_j)
        return out_i, out_j

    def _build_knn_adj(self, ii, jj, w):
        """
        论文 Algorithm 3 骨干图 (NMI 加权): kNN 候选边经 NMI 权重复核 —
          w_xy ≤ 0 (邻域重叠低于独立水平) 的边剔除, 保留边以 w_xy 为边权
          (0 < w_xy ≤ 1, 结构越一致权重越大), 结构信息直接参与消息传递;
          孤立点保留其候选边中 w 最大的那条 (权重下限 1e-3, 保证连通);
        然后 max(A, A^T) 对称化 + 权重 1 的自环 (w_xx=1) + D^{-1/2}ÂD^{-1/2}。
        """
        from scipy.sparse import coo_matrix, eye

        N = len(self.df_processed)
        if self.preserve_nonpositive_edges:
            ii_p, jj_p, w_p = ii, jj, np.maximum(w, 1e-3)
            isolated = np.array([], dtype=np.int64)
        elif self.prune_nmi_edges:
            keep = w > 0
            ii_p, jj_p, w_p = ii[keep], jj[keep], w[keep]
            has_edge = np.zeros(N, dtype=bool)
            has_edge[ii_p] = True
            has_edge[jj_p] = True
            isolated = np.where(~has_edge)[0]
            if len(isolated) > 0:
                # 每个孤立点在它的 k 条出边中保留 w 最大的那条
                iso_edges = np.where(np.isin(ii, isolated))[0]
                order = np.lexsort((-w[iso_edges], ii[iso_edges]))
                s = iso_edges[order]
                first = np.unique(ii[s], return_index=True)[1]
                s = s[first]
                ii_p = np.concatenate([ii_p, ii[s]])
                jj_p = np.concatenate([jj_p, jj[s]])
                w_p = np.concatenate([w_p, np.maximum(w[s], 1e-3)])
            print(f"[*] NMI 加权边图: 保留 {len(ii_p)}/{len(ii)} 条边 (w>0), "
                  f"边权范围 [{w_p.min():.4f}, {w_p.max():.4f}], "
                  f"孤立点 {len(isolated)} 个 (保留各自最优边)")
        else:
            ii_p, jj_p = ii, jj
            print("[*] [消融] 不做 NMI 权重剪枝 (保留全部 kNN 候选边, 二值)")
            w_p = np.ones(len(ii_p), dtype=np.float32)

        if self.edge_weight_mode == "uniform":
            w_p = np.ones_like(w_p)
        adj = coo_matrix((np.asarray(w_p, dtype=np.float32), (ii_p, jj_p)),
                         shape=(N, N))
        adj = adj.maximum(adj.T)                    # 对称化 (权重对称, 取 max)
        adj = adj + eye(N, dtype=np.float32)        # 自环权重 1 (w_xx=1)
        self._coo_to_norm_adj(adj.tocoo())

        n_edges = adj.nnz
        print(f"[*] kNN 邻接矩阵完成: 边数(含自环)={n_edges}, "
              f"平均度={n_edges/N:.1f}")

    # ============================================================
    # 仅为 kNN 候选对计算 NMI 边权, 供图剪枝和消息传递使用。
    # ============================================================
    def _compute_nmi_weights(self, knn_ii, knn_jj, counts, ne_x):
        print("[*] 计算 kNN 候选边的 NMI 权重...")

        if len(knn_ii) > 2_000_000:
            # 大规模: NMI 权重分块计算 (控制 n_pairs × D × 8B 内存)
            w = np.empty(len(knn_ii), dtype=np.float64)
            for s in range(0, len(knn_ii), 2_000_000):
                e = min(s + 2_000_000, len(knn_ii))
                w[s:e] = self._nmi_pair_weights(knn_ii[s:e], knn_jj[s:e],
                                                counts, ne_x)
        else:
            w = self._nmi_pair_weights(knn_ii, knn_jj, counts, ne_x)
        self._w_knn = w
        if len(w):
            print(f"[*] NMI 边权范围 [{w.min():.4f}, {w.max():.4f}], "
                  f"负权重对 {int((w < 0).sum())}/{len(w)}")
        return w

    def propagation_graphs(self, ii, jj, entropy, modes, *, device=None):
        """Apply the requested paper operators to the current candidate graph."""
        original = self.norm_adj.coalesce().to(device=device)
        graphs = {}
        if "original" in modes:
            graphs["original"] = original
        for mode, retention in FIXED_RETENTION.items():
            if mode in modes:
                graphs[mode] = retain_self(original, retention)
        if "entropy_gate" in modes:
            normalized = (entropy - entropy.min()) / max(float(np.ptp(entropy)), 1e-12)
            graphs["entropy_gate"] = retain_self(original, .5 * normalized)
        if "multiscale" in modes or "multiscale_retain050" in modes:
            radius = self._eps_a
            adjacency = self.norm_adj
            operators = [original]
            try:
                for scale in (.5, 2.0):
                    self._eps_a = [value * scale for value in radius]
                    counts, scaled_entropy = self._compute_neighborhood_entropy()
                    weights = self._nmi_pair_weights(ii, jj, counts, scaled_entropy)
                    self._build_knn_adj(ii, jj, weights)
                    operators.append(self.norm_adj.coalesce().to(device=device))
            finally:
                self._eps_a = radius
                self.norm_adj = adjacency
            multiscale = (sum(operators[1:], operators[0]) * (1 / 3)).coalesce()
            if "multiscale" in modes:
                graphs["multiscale"] = multiscale
            if "multiscale_retain050" in modes:
                graphs["multiscale_retain050"] = retain_self(multiscale, .5)
        return graphs

    # ============================================================
    # COO 邻接矩阵 → D^{-1/2}ÂD^{-1/2} 归一化 torch 稀疏张量
    # ============================================================
    def _coo_to_norm_adj(self, adj_sparse):
        """对称归一化: Â = A + I (调用前已加自环), D^{-1/2}ÂD^{-1/2}"""
        N = adj_sparse.shape[0]
        indices_t = torch.LongTensor(
            np.vstack([adj_sparse.row, adj_sparse.col]))
        values_t = torch.FloatTensor(adj_sparse.data)
        adj_sparse_tensor = torch.sparse_coo_tensor(
            indices_t, values_t, torch.Size([N, N]), device=self.device)

        degree = torch.sparse.sum(adj_sparse_tensor, dim=1).to_dense()
        d_inv_sqrt = torch.pow(degree, -0.5)
        d_inv_sqrt = torch.where(torch.isinf(d_inv_sqrt),
                                 torch.zeros_like(d_inv_sqrt), d_inv_sqrt)

        d_row = d_inv_sqrt[adj_sparse.row].to(self.device)
        d_col = d_inv_sqrt[adj_sparse.col].to(self.device)
        norm_values = d_row * values_t.to(self.device) * d_col

        adj_norm_sparse = torch.sparse_coo_tensor(
            indices_t, norm_values, torch.Size([N, N]),
            device=self.device).coalesce()

        self.adj = adj_sparse_tensor.coalesce()
        self.norm_adj = adj_norm_sparse

    # ============================================================
    # 半监督数据划分 (20% 有标签 → train/val 75:25, 80% 无标签 → eval)
    # ============================================================
    def _split_data(self):
        from sklearn.model_selection import train_test_split

        N = len(self.y_true)
        y = self.y_true.values

        print(f"\n[*] 半监督数据划分 (labeled_ratio={self.labeled_ratio}, "
              f"random_state={self.random_state})")

        all_indices = np.arange(N)
        try:
            labeled_idx, unlabeled_idx = train_test_split(
                all_indices, test_size=1.0 - self.labeled_ratio,
                random_state=self.random_state, stratify=y
            )
        except ValueError:
            labeled_idx, unlabeled_idx = train_test_split(
                all_indices, test_size=1.0 - self.labeled_ratio,
                random_state=self.random_state
            )

        n_labeled = len(labeled_idx)
        n_val = int(n_labeled * 0.25)

        y_labeled = y[labeled_idx]

        try:
            train_idx_rel, val_idx_rel = train_test_split(
                np.arange(n_labeled), test_size=n_val,
                random_state=self.random_state, stratify=y_labeled
            )
        except ValueError:
            train_idx_rel, val_idx_rel = train_test_split(
                np.arange(n_labeled), test_size=n_val,
                random_state=self.random_state
            )

        train_idx = labeled_idx[train_idx_rel]
        val_idx = labeled_idx[val_idx_rel]

        self.train_mask = np.zeros(N, dtype=bool)
        self.val_mask = np.zeros(N, dtype=bool)
        self.test_mask = np.zeros(N, dtype=bool)
        self.unlabeled_mask = np.zeros(N, dtype=bool)

        self.train_mask[train_idx] = True
        self.val_mask[val_idx] = True
        self.unlabeled_mask[unlabeled_idx] = True
        self.labeled_mask = self.train_mask | self.val_mask  # β/阈值选择用

        self.eval_mask = self.unlabeled_mask

        print(f"  训练集: {train_idx.size} ({train_idx.size/N*100:.1f}%), "
              f"异常比例={y[train_idx].mean():.4f}")
        print(f"  验证集: {val_idx.size} ({val_idx.size/N*100:.1f}%), "
              f"异常比例={y[val_idx].mean():.4f}")
        print(f"  无标签(→评估): {unlabeled_idx.size} ({unlabeled_idx.size/N*100:.1f}%)")

    # ============================================================
    # 训练: 邻域统计 → NE 特征增强 → NMI 图 → GCN → 异常分数
    # ============================================================
    def train_model(self):
        print("\n=== 模型训练 (NMIGOD: NE 增强 + NMI 加权图 + GCN) ===")

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        N = len(self.df_processed)

        # ---- Step 1: 属性邻域统计 (σ_a, ρ_a, ε_a) ----
        self._compute_attribute_statistics()

        # ---- Step 2: 对象邻域信息熵 NE(x) (不使用标签) ----
        counts, ne_x = self._compute_neighborhood_entropy()

        # NE(x) 归一化到 [0,1] 作为增强特征 (消融: noNE 时跳过)
        if self.use_ne_augment:
            ne_min, ne_max = ne_x.min(), ne_x.max()
            if ne_max > ne_min:
                ne_norm = (ne_x - ne_min) / (ne_max - ne_min)
            else:
                ne_norm = np.zeros_like(ne_x)
            X_aug = np.hstack([self.X_gcn_np, ne_norm.reshape(-1, 1)]).astype(np.float32)
            print(f"[*] NE(x) 特征增强完成: {self.X_gcn_np.shape[1]} → {X_aug.shape[1]} "
                  f"(NE 均值={ne_x.mean():.4f}, 范围 [{ne_x.min():.4f}, {ne_x.max():.4f}])")
        else:
            X_aug = self.X_gcn_np.astype(np.float32)
            print("[*] [消融] 不使用 NE(x) 特征增强")

        # ---- Step 3: kNN 候选对 + NMI 边权 + 骨干图 ----
        X_candidates = (X_aug if self.ne_candidate_distance else self.X_gcn_np)
        knn_ii, knn_jj = self._find_knn_pairs(X_candidates)
        weights = self._compute_nmi_weights(knn_ii, knn_jj, counts, ne_x)
        self._build_knn_adj(knn_ii, knn_jj, weights)
        if self.propagation_mode != "original":
            graphs = self.propagation_graphs(knn_ii, knn_jj, ne_x, (self.propagation_mode,))
            self.norm_adj = graphs[self.propagation_mode]

        # ---- Step 4: 半监督划分 + GCN 训练 (GCN-LOF 式: softmax + masked CE) ----
        self._split_data()

        if self.ne_node_feature:
            X_model = X_aug
        elif self.use_ne_augment:
            # Keep the same input width and initialization while removing only
            # the entropy signal from the GCN; candidate edges stay unchanged.
            X_model = X_aug.copy()
            X_model[:, -1] = 0.0
        else:
            X_model = self.X_gcn_np
        self.X_gcn_tensor = torch.tensor(
            X_model, dtype=torch.float32, device=self.device)
        self.y_tensor = torch.tensor(
            self.y_true.values, dtype=torch.long, device=self.device)

        self.train_mask_t = torch.tensor(self.train_mask, dtype=torch.bool,
                                          device=self.device)
        self.val_mask_t = torch.tensor(self.val_mask, dtype=torch.bool,
                                        device=self.device)

        in_features = X_model.shape[1]
        self.model = GCNClassifier(
            in_features=in_features,
            hidden1=self.hidden1,
            hidden2=self.hidden2,
            dropout=self.dropout
        ).to(self.device)

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.CrossEntropyLoss()

        n_pos_train = self.y_tensor[self.train_mask_t].sum().item()
        print(f"[*] 模型结构: 两层 GCN (1 隐藏层, GCN-LOF 式 softmax)")
        print(f"    输入维度={in_features} (原特征 + NE), 隐藏层={self.hidden1}, 输出=2")
        print(f"    训练标签 — 异常: {int(n_pos_train)}, "
              f"正常: {int(self.train_mask.sum() - n_pos_train)}")
        print(f"[*] 开始训练 (epochs={self.epochs}, lr={self.lr}, device={self.device})...")

        best_state = None
        best_epoch = 0
        best_val = float('inf')
        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            logits, _ = self.model(self.X_gcn_tensor, self.norm_adj)

            loss = criterion(logits[self.train_mask_t],
                             self.y_tensor[self.train_mask_t])

            loss.backward()
            optimizer.step()
            self.epochs_trained = epoch + 1

            if self.early_stopping_patience is not None and self.val_mask_t.any():
                self.model.eval()
                with torch.no_grad():
                    val_logits, _ = self.model(self.X_gcn_tensor, self.norm_adj)
                    val_loss = criterion(val_logits[self.val_mask_t],
                                         self.y_tensor[self.val_mask_t]).item()
                self.model.train()
                if val_loss < best_val - 1e-5:
                    best_val = val_loss
                    best_epoch = epoch + 1
                    best_state = {key: value.detach().clone()
                                  for key, value in self.model.state_dict().items()}
                elif epoch + 1 >= 30 and epoch + 1 - best_epoch >= self.early_stopping_patience:
                    break

            if (epoch + 1) % 50 == 0:
                with torch.no_grad():
                    probs = F.softmax(logits, dim=1)
                    preds = probs.argmax(dim=1)

                    train_acc = (preds[self.train_mask_t] ==
                                self.y_tensor[self.train_mask_t]).float().mean().item()
                    val_acc = ((preds[self.val_mask_t] ==
                                self.y_tensor[self.val_mask_t]).float().mean().item()
                               if self.val_mask_t.any() else None)
                val_acc_text = f"{val_acc:.4f}" if val_acc is not None else "N/A"
                print(f"  Epoch [{epoch+1}/{self.epochs}]  Loss: {loss.item():.6f}  "
                      f"Train Acc: {train_acc:.4f}  Val Acc: {val_acc_text}")

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.best_val_loss = best_val
        print(f"[*] GCN 训练完成 ({self.epochs_trained}/{self.epochs} epochs)。")

    # ============================================================
    # 最终异常分数是 GCN 对异常类的预测概率。
    # ============================================================
    def get_anomaly_scores(self):
        print("\n=== 生成异常分数 (GCN 异常类概率) ===")

        self.model.eval()
        with torch.no_grad():
            logits, h = self.model(self.X_gcn_tensor, self.norm_adj)
            probs = F.softmax(logits, dim=1)
            gcn_raw = probs[:, 1].cpu().numpy().astype(np.float64)
            self.h_embeddings = h.cpu().numpy()
        self.scores = gcn_raw
        self.s_gcn = gcn_raw
        self.gcn_scores = gcn_raw
        print(f"异常类概率范围: [{gcn_raw.min():.4f}, {gcn_raw.max():.4f}]")

    def optimize_threshold(self):
        print("\n=== 阈值优化 (排名位置网格, 论文策略; F1 在有标签集上评估) ===")
        if self.scores is None:
            raise ValueError("未生成异常分数")

        N = len(self.scores)
        # 候选位置: top 1%, 之后每 1% 到 10%, 每 5% 到 50%, 每 10% 到 100%
        pcts = (list(range(1, 11))
                + list(range(15, 51, 5))
                + list(range(60, 101, 10)))
        sorted_scores = np.sort(self.scores)[::-1]
        cand_thr = np.unique([
            sorted_scores[max(0, min(N - 1,
                                     int(np.ceil(pct / 100.0 * N)) - 1))]
            for pct in pcts
        ])

        # 阈值在有标签集 (train ∪ val) 上按 F1 选择 (避免小验证集噪声)
        lab_scores = self.scores[self.labeled_mask]
        lab_y_true = self.y_true.values[self.labeled_mask]

        best_f1 = -1
        best_thresh = 0.0
        for thresh in cand_thr:
            y_pred = (lab_scores >= thresh).astype(int)
            f1 = f1_score(lab_y_true, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh
        self.best_threshold = float(best_thresh)
        print(f"最佳阈值：{best_thresh:.4f}, "
              f"对应有标签集 F1 分数：{best_f1:.4f}")

    def calculate_metrics_and_topk(self):
        print("\n=== 计算评估指标 (评估集 = 无标签集) ===")
        y_pred = (self.scores >= self.best_threshold).astype(int)

        eval_scores = self.scores[self.eval_mask]
        eval_y_true = self.y_true[self.eval_mask]
        eval_pred = y_pred[self.eval_mask]

        precision = precision_score(eval_y_true, eval_pred, zero_division=0)
        recall = recall_score(eval_y_true, eval_pred, zero_division=0)
        f1 = f1_score(eval_y_true, eval_pred, zero_division=0)
        auc_score = (roc_auc_score(eval_y_true, eval_scores)
                     if eval_y_true.nunique() == 2 else np.nan)

        metrics_df = pd.DataFrame({
            'Metric': ['Precision', 'Recall', 'F1-Score', 'AUC'],
            'Value': [round(precision, 4), round(recall, 4),
                      round(f1, 4), round(auc_score, 4)]
        })
        metrics_path = os.path.join(self.output_folder, "metrics.csv")
        metrics_df.to_csv(metrics_path, index=False)
        print(f"基础指标已保存至：{metrics_path}")
        print(f"  Precision={precision:.4f}, Recall={recall:.4f}, "
              f"F1={f1:.4f}, AUC={auc_score:.4f}")

        eval_labels = eval_y_true.to_numpy(dtype=int)
        eval_scores_np = np.asarray(eval_scores, dtype=float)
        total_count = len(eval_labels)
        total_true_anomalies = int(eval_labels.sum())
        percentages = (list(range(1, 11)) + list(range(15, 51, 5))
                       + list(range(60, 101, 10)))
        k_list = sorted({max(1, int(np.ceil(total_count * pct / 100)))
                         for pct in percentages})

        ranked_labels = eval_labels[np.argsort(-eval_scores_np, kind='stable')]
        topk_results = []
        for k in k_list:
            tp = int(ranked_labels[:k].sum())
            prec_k = tp / k
            rec_k = tp / total_true_anomalies if total_true_anomalies > 0 else 0.0
            f1_k = ((2 * prec_k * rec_k / (prec_k + rec_k))
                    if (prec_k + rec_k) > 0 else 0.0)

            topk_results.append({
                'Top_K': k,
                'Percentage(%)': round(k / total_count * 100, 2),
                'Precision': round(prec_k, 4),
                'Recall': round(rec_k, 4),
                'F1-Score': round(f1_k, 4),
                'AUC': round(auc_score, 4),
                'Anomaly_Count_In_TopK': tp
            })

        topk_df = pd.DataFrame(topk_results)
        topk_path = os.path.join(self.output_folder, "topk_metrics.csv")
        topk_df.to_csv(topk_path, index=False)
        print(f"Top-K 分析已保存至：{topk_path}")
        return y_pred

    def save_results(self, y_pred):
        print("\n=== 保存详细结果 ===")
        split_labels = np.full(len(self.scores), 'unlabeled', dtype=object)
        split_labels[self.train_mask] = 'train'
        split_labels[self.val_mask] = 'val'
        split_labels[self.test_mask] = 'test'

        self.results_df = pd.DataFrame({
            'Original_Index': self.df_raw.index,
            'Anomaly_Score': self.scores,
            'GCN_Score': self.s_gcn,
            'Detection_Result': y_pred,
            'True_Label': self.y_true.values,
            'Split': split_labels
        })
        result_path = os.path.join(self.output_folder, "detection_results.csv")
        self.results_df.to_csv(result_path, index=False)
        print(f"详细检测结果已保存至：{result_path}")

    def _run_cli(self):
        import argparse
        parser = argparse.ArgumentParser(
            description='NMIGOD 异常检测 - 命令行模式')
        parser.add_argument('--datasets', '-D', type=str, required=True,
                            help='数据集CSV文件路径, 多个用逗号分隔')
        parser.add_argument('--target', '-t', type=str, required=True,
                            help='真实标签列名')
        parser.add_argument('--anomaly', '-a', type=str, required=True,
                            help='异常值, 逗号分隔')
        parser.add_argument('--output', '-o', type=str, default='./output',
                            help='输出文件夹路径')
        parser.add_argument('--hidden1', type=int, default=128,
                            help='GCN 隐藏层维度 (默认: 128)')
        parser.add_argument('--epochs', type=int, default=200,
                            help='训练轮数 (默认: 200)')
        parser.add_argument('--lr', type=float, default=0.01,
                            help='学习率 (默认: 0.01)')
        parser.add_argument('--k-neighbors', type=int, default=10,
                            help='邻居数 k (X\' 上 kNN 的 k, 默认: 10)')
        parser.add_argument('--propagation-mode', choices=MODES, default=self.propagation_mode,
                            help='指定论文中的传播配置')
        parser.add_argument('--use-euclidean', action='store_true',
                            help='消融: kNN 距离退回欧氏 one-hot (默认: 论文版 HEOM)')
        parser.add_argument('--no-nmi-prune', action='store_true',
                            help='消融: kNN 候选边不做 NMI 权重剪枝 (默认: 论文版剪枝 w>0)')
        parser.add_argument('--no-adaptive-radius', action='store_true',
                            help='消融 noAda: 固定半径 ε_a=σ_a (ρ=0)')
        parser.add_argument('--no-ne-augment', action='store_true',
                            help='消融 noNE: 不拼接 NE(x) 增强特征')
        args = parser.parse_args()

        paths = [p.strip() for p in args.datasets.split(',') if p.strip()]
        anomaly_vals = [v.strip() for v in args.anomaly.split(',') if v.strip()]

        self.hidden1 = args.hidden1
        self.epochs = args.epochs
        self.lr = args.lr
        self.k_neighbors = args.k_neighbors
        self.propagation_mode = args.propagation_mode
        self.use_heom_distance = not args.use_euclidean
        self.prune_nmi_edges = not args.no_nmi_prune
        self.use_adaptive_radius = not args.no_adaptive_radius
        self.use_ne_augment = not args.no_ne_augment

        for fp in paths:
            if not os.path.exists(fp):
                print(f"错误: 文件不存在 - {fp}")
                continue
            df = pd.read_csv(fp)
            dataset_name = os.path.splitext(os.path.basename(fp))[0]
            self.dataset_configs.append({
                'file_path': fp, 'df_raw': df,
                'target_column': args.target,
                'anomaly_values': anomaly_vals,
                'output_folder': args.output,
                'dataset_name': dataset_name
            })

        if not self.dataset_configs:
            print("未配置任何有效数据集，程序退出。")
            return
        self._execute_pipeline()

    def _execute_pipeline(self):
        for cfg in self.dataset_configs:
            self.df_raw = cfg['df_raw']
            self.target_column = cfg['target_column']
            self.anomaly_values = cfg['anomaly_values']
            self.output_folder = cfg['output_folder']
            dataset_name = cfg['dataset_name']

            ds_out_folder = os.path.join(self.output_folder, dataset_name)
            os.makedirs(ds_out_folder, exist_ok=True)
            self.output_folder = ds_out_folder

            print(f"\n{'='*30} 开始处理: {dataset_name} {'='*30}")
            self.preprocess_data()
            self.train_model()
            self.get_anomaly_scores()
            self.optimize_threshold()
            y_pred = self.calculate_metrics_and_topk()
            self.save_results(y_pred)

        print("\n=== 所有数据集流程执行完毕 ===")

    def run(self):
        try:
            if len(sys.argv) > 1:
                self._run_cli()
            else:
                self.get_user_inputs()
                if not self.dataset_configs:
                    print("未配置任何数据集，程序退出。")
                    return
                self._execute_pipeline()
        except SystemExit:
            pass
        except Exception as e:
            print(f"\n发生错误：{e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    system = AnomalyDetectionFramework()
    system.run()
