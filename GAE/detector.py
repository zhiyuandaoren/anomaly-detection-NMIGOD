import pandas as pd
import numpy as np
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import OPTICS
from sklearn.metrics.pairwise import euclidean_distances
import warnings

warnings.filterwarnings('ignore')


# ============================================================
# GAE 模型定义 — 基于图自编码器的异常检测
# Rahimi & Javadi, "Application of graph autoencoder in outlier
# detection", Applied Soft Computing 196 (2026) 114953
#
# 流程 (遵循论文):
#   1. OPTICS 聚类 → POS 得分识别并移除 Top-N 可能异常点 (清洗训练集)
#   2. 距离加权邻接矩阵 A = I + W (k-NN 图, 单次传播 X' = X·A)
#   3. 8 层对称自编码器 (瓶颈维度 = 本征维度估计), Lasso 损失训练
#   4. 异常分数 OF_i = 1/2 ||x̂_i - x'_i||² (重建误差, 越高越异常)
# ============================================================


class GAEAutoencoder(nn.Module):
    """
    8 层对称自编码器: d → U1 → U2 → U3 → d_b → U3 → U2 → U1 → d
    隐藏层使用 ReLU 激活 (论文), 输出层保持线性以便重建标准化特征。
    """

    def __init__(self, in_dim, hidden_dims, bottleneck_dim):
        super(GAEAutoencoder, self).__init__()
        dims = [in_dim] + list(hidden_dims) + [bottleneck_dim] \
               + list(hidden_dims[::-1]) + [in_dim]

        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:      # 最后一层 (输出) 不加激活
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        self.linear_layers = [m for m in self.net if isinstance(m, nn.Linear)]

    def forward(self, x):
        return self.net(x)

    def l1_penalty(self):
        """Lasso 正则项: Σ_l ||W^[l]||_1"""
        return sum(m.weight.abs().sum() for m in self.linear_layers)


# ============================================================
# 异常检测框架 (遵循项目统一接口)
# ============================================================
class AnomalyDetectionFramework:
    def __init__(self, k_neighbors=10, epochs=20, lr=0.001, lambda_lasso=1e-3,
                 min_samples=5, clean_strategy=1, random_state=42,
                 assumed_outlier_fraction=0.10):
        self.df_raw = None
        self.df_processed = None
        self.feature_columns = []
        self.target_column = None
        self.exclude_columns = []
        self.anomaly_values = []
        self.y_true = None
        self.scores = None
        self.results_df = None
        self.best_threshold = None
        self.output_folder = "./output"

        # GAE 超参数
        self.k_neighbors = k_neighbors    # k-NN 图的 k (论文: {5,10,15,20})
        self.epochs = epochs              # 训练轮数 (论文: 20)
        self.lr = lr                      # Adam 学习率
        self.lambda_lasso = lambda_lasso  # Lasso 损失正则系数 λ
        self.min_samples = min_samples    # OPTICS 最小邻域点数
        self.clean_strategy = clean_strategy  # POS 策略: 1=Eq.(8), 2=高斯 Eq.(9)
        self.random_state = random_state
        self.assumed_outlier_fraction = assumed_outlier_fraction

        # 内部状态
        self.dataset_configs = []
        self.preprocessor = None
        self.numeric_features = []
        self.categorical_features = []
        self.X_features = None            # 预处理后的特征矩阵 (numpy)
        self.model = None
        self.clean_mask = None            # 清洗后训练掩码 (True=用于训练)
        self.probable_outlier_idx = None  # 移除的可能异常点索引
        self.bottleneck_dim = None        # 本征维度 (瓶颈层维度)
        self.hidden_dims = None           # [U1, U2, U3]

        # 设备配置: 优先 GPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ============================================================
    # 数据预处理 (与 GCN 等其他算法保持一致)
    # ============================================================
    def preprocess_data(self):
        print("\n=== 数据预处理 (GAE) ===")
        self.df_processed = self.df_raw.copy()

        # 1. 构建真实标签 (仅用于评估)
        def map_anomaly(val):
            if pd.isna(val):
                return 0
            str_val = str(val).strip()
            return 1 if str_val in self.anomaly_values else 0

        self.y_true = self.df_processed[self.target_column].apply(map_anomaly)

        # 2. 确定特征列
        all_cols = set(self.df_processed.columns)
        drop_cols = {self.target_column}
        self.feature_columns = list(all_cols - drop_cols)
        print(f"用于训练的特征列数量：{len(self.feature_columns)}")

        # 3. 缺失值填充
        for col in self.feature_columns:
            if pd.api.types.is_numeric_dtype(self.df_processed[col]):
                self.df_processed.loc[:, col] = self.df_processed[col].fillna(
                    self.df_processed[col].mean())
            else:
                self.df_processed.loc[:, col] = self.df_processed[col].fillna("Unknown")

        # 4. 分离数值与分类特征
        self.numeric_features = [
            c for c in self.feature_columns
            if pd.api.types.is_numeric_dtype(self.df_processed[c])
        ]
        self.categorical_features = [
            c for c in self.feature_columns
            if c not in self.numeric_features
        ]

        # 5. 数值标准化 + 分类 One-Hot 编码
        transformers = []
        if self.numeric_features:
            transformers.append(('num', StandardScaler(), self.numeric_features))
        if self.categorical_features:
            transformers.append(
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
                 self.categorical_features))
        self.preprocessor = ColumnTransformer(transformers=transformers)

        X_processed = self.preprocessor.fit_transform(self.df_processed[self.feature_columns])
        self.X_features = X_processed.astype(np.float32)
        print(f"预处理后特征维度：{self.X_features.shape}")

    # ============================================================
    # 本征维度估计 (论文 Eq. 21-22)
    # μ_i = d2/d1 (第二/第一近邻距离比), 拟合过原点直线
    # (log μ_i, -log(1 - F_emp(μ_i))) 的斜率 = 本征维度
    # ============================================================
    def _intrinsic_dimension(self, X, trials=5, subsample=1000, seed=0):
        rng = np.random.RandomState(seed)
        n = X.shape[0]
        m = min(n, subsample)
        slopes = []

        nbrs = NearestNeighbors(n_neighbors=3, n_jobs=-1).fit(X)
        for _ in range(trials):
            idx = rng.choice(n, size=m, replace=False)
            dist, _ = nbrs.kneighbors(X[idx])
            d1, d2 = dist[:, 1], dist[:, 2]
            valid = d1 > 0
            d1, d2 = d1[valid], d2[valid]
            if len(d1) < 10:
                continue
            mu = d2 / d1
            mu_s = np.sort(mu)
            f_emp = np.arange(1, len(mu_s) + 1) / len(mu_s)
            # 排除 f_emp = 1 (此时 -log(1 - f_emp) 无定义)
            keep = f_emp < 1.0
            x = np.log(mu_s[keep])
            y = -np.log(1.0 - f_emp[keep])
            denom = float(x @ x)
            if not np.isfinite(denom) or denom <= 1e-12:
                continue
            slope = float((x @ y) / denom)          # 过原点线性回归斜率
            if np.isfinite(slope):
                slopes.append(slope)

        if not slopes:
            return 2
        d_b = int(round(np.clip(max(slopes), 0.5, 64.0)))  # 取多次估计的最大值
        return int(np.clip(d_b, 2, max(2, min(X.shape[1], 32))))

    # ============================================================
    # 距离加权邻接矩阵 (论文 Eq. 14-15)
    # W(x_i, x_j) = ||x_i - x_j|| / Σ_{x_j∈N_k(x_i)} ||x_i - x_j||, 否则 0
    # A = I + W; 传播 X' = A·X  (论文: 单次传播最优)
    # ============================================================
    def _build_adjacency(self, X, k):
        N = X.shape[0]
        k = min(k, N - 1)
        if k < 1:
            # N=1 退化情况
            idx = torch.LongTensor([[0], [0]])
            vals = torch.FloatTensor([1.0])
            return torch.sparse_coo_tensor(idx, vals, (N, N),
                                           device=self.device).coalesce()

        nbrs = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(X)
        dist, ind = nbrs.kneighbors(X)
        dist, ind = dist[:, 1:], ind[:, 1:]        # 跳过自身
        k_actual = ind.shape[1]

        row = np.repeat(np.arange(N), k_actual)
        col = ind.ravel()
        dvals = dist.ravel().astype(np.float32)
        wsum = dist.sum(axis=1).astype(np.float32)
        w = dvals / np.maximum(wsum[row], 1e-12)

        rows = np.concatenate([row, np.arange(N)])
        cols = np.concatenate([col, np.arange(N)])
        vals = np.concatenate([w, np.ones(N, dtype=np.float32)])

        idx = torch.LongTensor(np.vstack([rows, cols]))
        vals_t = torch.FloatTensor(vals)
        A = torch.sparse_coo_tensor(idx, vals_t, (N, N),
                                    device=self.device).coalesce()
        return A

    # ============================================================
    # POS 可能异常点识别 (论文 Eq. 8 / Eq. 9)
    # POS(i) = density(i) / (1 + distance(i) * Σ_{j=1..k} ||x_i - x_j||)
    #   density(i): 簇内与 x_i 距离小于截断距离 dist_cj 的点数
    #   dist_cj = mean_cj + 2 * std_cj (簇内两两距离)
    #   distance(i): 到簇内最近高密度点的距离 (DPC 风格)
    # 升序排列, Top-N (N = 真实异常数, 论文设定) 为可能异常点
    # ============================================================
    def _identify_probable_outliers(self, X):
        n = X.shape[0]
        # The paper assumes the number of outliers is supplied. For this
        # unsupervised benchmark it is fixed in advance, never read from y.
        n_out = max(1, int(np.ceil(n * self.assumed_outlier_fraction)))
        pos = np.full(n, np.inf)

        if n_out <= 0 or n_out >= n - 5:
            self.probable_outlier_idx = np.array([], dtype=np.int64)
            return np.ones(n, dtype=bool)

        print(f"[*] OPTICS 聚类 (min_samples={self.min_samples})...")
        optics = OPTICS(min_samples=self.min_samples, metric='minkowski')
        labels = optics.fit_predict(X)

        # 全局 k 近邻距离和 Σ_{j=1..k} ||x_i - x_j|| (与图构建共用 k)
        k_knn = min(self.k_neighbors, n - 1)
        nbrs_knn = NearestNeighbors(n_neighbors=k_knn + 1, n_jobs=-1).fit(X)
        knn_dist, _ = nbrs_knn.kneighbors(X)
        knn_sum = knn_dist[:, 1:].sum(axis=1).astype(np.float64)

        # OPTICS 噪声点: 低密度区域 → 直接视为可能异常 (POS=0)
        noise_mask = labels == -1
        pos[noise_mask] = 0.0

        rng = np.random.RandomState(self.random_state)
        cluster_labels = np.unique(labels[~noise_mask])

        for c in cluster_labels:
            idx = np.where(labels == c)[0]
            m = len(idx)
            if m <= 2:
                # 过小的簇: 稀疏密度 → 可能异常
                pos[idx] = 0.0
                continue
            Xc = X[idx]

            if m <= 1200:
                # 小簇: 精确计算两两距离
                D = euclidean_distances(Xc)
                triu = np.triu_indices(m, k=1)
                pw = D[triu]
                cutoff = pw.mean() + 2.0 * pw.std()
                density = (D < cutoff).sum(axis=1) - 1          # 排除自身
                dist_hi = np.zeros(m, dtype=np.float64)
                order = np.argsort(-density)                     # 密度降序
                # 对每个点找最近的高密度点 (DPC 的 δ)
                for i in range(m):
                    denser = density > density[i]
                    if denser.any():
                        dist_hi[i] = D[i, denser].min()
                    else:
                        dist_hi[i] = D[i].max()
            else:
                # 大簇: 采样估计截断距离, 半径查询估计密度
                a = rng.randint(0, m, 2000)
                b = rng.randint(0, m, 2000)
                pw = np.linalg.norm(Xc[a] - Xc[b], axis=1)
                cutoff = pw.mean() + 2.0 * pw.std()

                nbrs_r = NearestNeighbors(radius=cutoff, n_jobs=-1).fit(Xc)
                density = np.array(
                    [len(s) - 1 for s in nbrs_r.radius_neighbors(Xc, return_distance=False)],
                    dtype=np.float64)

                # 最近高密度点: 在 32 近邻内搜索 (密度最高点回退到最大距离)
                kk = min(32, m - 1)
                nbrs_h = NearestNeighbors(n_neighbors=kk + 1, n_jobs=-1).fit(Xc)
                d_h, ind_h = nbrs_h.kneighbors(Xc)
                d_h, ind_h = d_h[:, 1:], ind_h[:, 1:]
                dist_hi = np.zeros(m, dtype=np.float64)
                for i in range(m):
                    denser = density[ind_h[i]] > density[i]
                    if denser.any():
                        dist_hi[i] = d_h[i, denser].min()
                    else:
                        dist_hi[i] = d_h[i].max()

            if self.clean_strategy == 1:
                # 策略 I (论文 Eq. 8, 提出的改进公式)
                pos_c = density / (1.0 + dist_hi * knn_sum[idx])
            else:
                # 策略 II (论文 Eq. 9-10, 高斯距离函数)
                mu_d, sigma_d = dist_hi.mean(), dist_hi.std() + 1e-12
                f_gauss = (1.0 / np.sqrt(2.0 * np.pi * sigma_d ** 2)) * \
                          np.exp(-((dist_hi - mu_d) ** 2) / (2.0 * sigma_d ** 2))
                pos_c = density * f_gauss
            pos[idx] = pos_c

        # 升序取 Top-N 为可能异常点
        probable = np.argsort(pos)[:n_out]
        self.probable_outlier_idx = probable
        clean_mask = np.ones(n, dtype=bool)
        clean_mask[probable] = False
        print(f"[*] 可能异常点移除: {n_out}/{n} ({n_out/n*100:.1f}%), "
              f"其中 OPTICS 噪声 {int(noise_mask.sum())} 个")
        return clean_mask

    # ============================================================
    # 模型训练 — 清洗数据上的 8 层自编码器 (Lasso 损失)
    # ============================================================
    def train_model(self):
        print("\n=== 模型训练 (GAE 自编码器, Lasso 损失) ===")

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X = self.X_features
        n, d = X.shape

        # 1. OPTICS + POS 清洗 (移除可能异常点后训练)
        self.clean_mask = self._identify_probable_outliers(X)
        X_clean = X[self.clean_mask]

        # 2. 清洗数据上的距离加权邻接矩阵 A, 单次传播 X' = A·X
        A_clean = self._build_adjacency(X_clean, self.k_neighbors)
        Xc_t = torch.tensor(X_clean, dtype=torch.float32, device=self.device)
        Xp_clean = torch.sparse.mm(A_clean, Xc_t)
        print(f"[*] 单次距离矩阵传播完成: X' = A·X ({Xp_clean.shape})")

        # 3. 本征维度估计 → 瓶颈维度, 确定隐藏层结构
        self.bottleneck_dim = self._intrinsic_dimension(X_clean)
        U1 = min(d, 128)
        U2 = min(d, 64)
        U3 = min(d, 32)
        self.hidden_dims = [max(U1, self.bottleneck_dim + 4),
                            max(U2, self.bottleneck_dim + 3),
                            max(U3, self.bottleneck_dim + 2)]
        print(f"[*] 模型结构: 8 层对称自编码器 "
              f"d={d} → {self.hidden_dims} → d_b={self.bottleneck_dim}")

        # 4. 构建模型与优化器
        self.model = GAEAutoencoder(
            in_dim=d, hidden_dims=self.hidden_dims,
            bottleneck_dim=self.bottleneck_dim).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # 5. 训练循环 — Lasso 损失 = MSE + λ Σ||W||_1 (论文 Eq. 19)
        print(f"[*] 开始训练 (epochs={self.epochs}, lr={self.lr}, "
              f"lambda={self.lambda_lasso}, device={self.device})...")
        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            x_recon = self.model(Xp_clean)
            mse = F.mse_loss(x_recon, Xp_clean)
            l1 = self.model.l1_penalty()
            loss = mse + self.lambda_lasso * l1
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch [{epoch+1}/{self.epochs}]  Loss: {loss.item():.6f}  "
                      f"(MSE={mse.item():.6f}, L1={l1.item():.4f})")

        print("[*] GAE 训练完成。")

    # ============================================================
    # 生成异常分数 — 重建误差 OF (论文 Eq. 23)
    # ============================================================
    def get_anomaly_scores(self):
        print("\n=== 生成异常分数 (重建误差 OF) ===")
        X = self.X_features
        n = X.shape[0]

        # 全量数据上的邻接矩阵 (评估包含被移除的可能异常点)
        A_full = self._build_adjacency(X, self.k_neighbors)
        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
        Xp_full = torch.sparse.mm(A_full, X_t)

        self.model.eval()
        with torch.no_grad():
            x_recon = self.model(Xp_full)
            # OF_i = 1/2 ||x̂_i - x'_i||²
            of = 0.5 * ((x_recon - Xp_full) ** 2).sum(dim=1)
            self.scores = of.cpu().numpy().astype(np.float64)

        print(f"异常分数计算完成, 范围: [{self.scores.min():.4f}, {self.scores.max():.4f}]")

    # ============================================================
    # 阈值优化 (基于 F1 分数, 全量数据 — 与 ADFNR 等无监督算法一致)
    # ============================================================
    def optimize_threshold(self):
        print("\n=== 阈值优化 ===")
        if self.scores is None:
            raise ValueError("未生成异常分数")
        best_f1, best_thresh = -1, 0
        thresholds = np.unique(self.scores)
        if len(thresholds) > 100:
            thresholds = np.percentile(self.scores, np.linspace(0, 100, 100))

        for thresh in thresholds:
            y_pred = (self.scores >= thresh).astype(int)
            if np.sum(y_pred) == 0:
                continue
            try:
                f1 = f1_score(self.y_true, y_pred, zero_division=0)
                if f1 > best_f1:
                    best_f1, best_thresh = f1, thresh
            except Exception:
                continue
        self.best_threshold = best_thresh
        print(f"最佳阈值：{best_thresh:.4f}, 对应 F1 分数：{best_f1:.4f}")

    # ============================================================
    # 评估指标与 Top-K 分析 (全量数据)
    # ============================================================
    def calculate_metrics_and_topk(self):
        print("\n=== 计算评估指标 ===")
        y_pred = (self.scores >= self.best_threshold).astype(int)
        precision = precision_score(self.y_true, y_pred, zero_division=0)
        recall = recall_score(self.y_true, y_pred, zero_division=0)
        f1 = f1_score(self.y_true, y_pred, zero_division=0)

        try:
            auc_score = roc_auc_score(self.y_true, self.scores)
        except Exception:
            auc_score = 0.0

        metrics_data = {
            'Metric': ['Precision', 'Recall', 'F1-Score', 'AUC'],
            'Value': [round(precision, 4), round(recall, 4), round(f1, 4), round(auc_score, 4)]
        }
        metrics_df = pd.DataFrame(metrics_data)
        metrics_path = os.path.join(self.output_folder, "metrics.csv")
        metrics_df.to_csv(metrics_path, index=False)
        print(f"基础指标已保存至：{metrics_path}")
        print(f"  Precision={precision:.4f}, Recall={recall:.4f}, "
              f"F1={f1:.4f}, AUC={auc_score:.4f}")

        # Top-K 指标 (与框架一致)
        total_count = len(self.scores)
        total_true_anomalies = int(self.y_true.sum())

        k_list = []
        for pct in range(1, 11):
            k_list.append(max(1, int(total_count * pct / 100)))
        for pct in range(15, 51, 5):
            k_list.append(max(1, int(total_count * pct / 100)))
        for pct in range(60, 101, 10):
            k_list.append(max(1, int(total_count * pct / 100)))
        k_list = sorted(list(set([min(k, total_count) for k in k_list])))

        sorted_indices = np.argsort(-self.scores)
        topk_results = []
        for k in k_list:
            top_k_indices = sorted_indices[:k]
            y_true_topk = self.y_true.iloc[top_k_indices]
            tp = int(y_true_topk.sum())

            prec_k = tp / k if k > 0 else 0.0
            rec_k = tp / total_true_anomalies if total_true_anomalies > 0 else 0.0
            f1_k = (2 * prec_k * rec_k / (prec_k + rec_k)) if (prec_k + rec_k) > 0 else 0.0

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

    # ============================================================
    # 保存详细结果
    # ============================================================
    def save_results(self, y_pred):
        print("\n=== 保存详细结果 ===")
        self.results_df = pd.DataFrame({
            'Original_Index': self.df_raw.index,
            'Anomaly_Score': self.scores,
            'Detection_Result': y_pred,
            'True_Label': self.y_true.values
        })
        result_path = os.path.join(self.output_folder, "detection_results.csv")
        self.results_df.to_csv(result_path, index=False)
        print(f"详细检测结果已保存至：{result_path}")

    # ============================================================
    # 交互式输入 (保留以兼容手动运行)
    # ============================================================
    def get_user_inputs(self):
        print("=== GAE 异常检测系统初始化 (支持多数据集) ===")
        while True:
            file_paths = input("请输入数据集文件路径 (CSV，多个请用逗号分隔): ").strip()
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
            while True:
                target_col = input("请输入作为真实标签的异常列名: ").strip()
                if target_col in df.columns:
                    break
                print("列名不存在，请重新输入。")
            anomaly_input = input("请输入代表'异常'的值 (多个用逗号分隔): ").strip()
            anomaly_vals = [v.strip() for v in anomaly_input.split(',')] if anomaly_input else []
            out_folder = input("请输入结果保存的文件夹路径 (默认 ./output): ").strip() or "./output"
            os.makedirs(out_folder, exist_ok=True)
            self.dataset_configs.append({
                'file_path': fp, 'df_raw': df,
                'target_column': target_col,
                'anomaly_values': anomaly_vals,
                'output_folder': out_folder,
                'dataset_name': os.path.splitext(os.path.basename(fp))[0]
            })

    # ============================================================
    # 命令行模式 (兼容 run_all_datasets.py 批量运行)
    # ============================================================
    def _run_cli(self):
        import argparse
        parser = argparse.ArgumentParser(description='GAE 异常检测 - 命令行模式')
        parser.add_argument('--dataset', '-d', type=str, required=True,
                            help='数据集CSV文件路径')
        parser.add_argument('--target', '-t', type=str, required=True,
                            help='真实标签列名')
        parser.add_argument('--anomaly', '-a', type=str, required=True,
                            help='异常值, 逗号分隔 (如 "1,-1")')
        parser.add_argument('--output', '-o', type=str, default='./output',
                            help='输出文件夹路径')
        parser.add_argument('--k-neighbors', type=int, default=10,
                            help='k-NN 图的 k 值 (默认: 10)')
        parser.add_argument('--epochs', type=int, default=20,
                            help='训练轮数 (默认: 20)')
        parser.add_argument('--lr', type=float, default=0.001,
                            help='学习率 (默认: 0.001)')
        parser.add_argument('--lambda-lasso', type=float, default=1e-3,
                            help='Lasso 正则系数 (默认: 1e-3)')
        args = parser.parse_args()

        if not os.path.exists(args.dataset):
            print(f"错误: 文件不存在 - {args.dataset}")
            return
        df = pd.read_csv(args.dataset)
        anomaly_vals = [v.strip() for v in args.anomaly.split(',') if v.strip()]

        self.k_neighbors = args.k_neighbors
        self.epochs = args.epochs
        self.lr = args.lr
        self.lambda_lasso = args.lambda_lasso

        self.dataset_configs.append({
            'file_path': args.dataset, 'df_raw': df,
            'target_column': args.target,
            'anomaly_values': anomaly_vals,
            'output_folder': args.output,
            'dataset_name': os.path.splitext(os.path.basename(args.dataset))[0]
        })
        self._execute_pipeline()

    # ============================================================
    # 流水线执行
    # ============================================================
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
