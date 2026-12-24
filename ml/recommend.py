"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。
"""
import numpy as np


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        return self

    def score(self, R):
        S = self.S_.copy()
        for j in range(S.shape[0]):
            if self.topk < S.shape[0]:
                keep = np.argsort(S[j])[::-1][:self.topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        return R @ S


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam * (||P||^2 + ||Q||^2)。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解(SocialMF, 课内社交推荐算法)。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_ij W_ij * ||P_i - P_j||^2
    其中 W 为社交关系矩阵, alpha 控制社交正则强度。

    social_rule:
      "grad"   正确的梯度下降(默认): P_i -= lr * alpha * sum_j W_ij (P_i - P_j)
      "legacy" 复现基线缺陷(符号写反, 相当于沿社交项梯度上升): P_i += lr * alpha * diff
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42,
                 social_rule="grad"):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed
        self.social_rule = social_rule

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        D = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                # 社交正则: 让关系紧密的用户向量彼此靠近
                if D[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    if self.social_rule == "legacy":
                        self.P_[i] += self.lr * self.alpha * diff
                    else:
                        # 目标对 P_i 的梯度为 2*alpha*diff(系数 2 可并入 alpha/学习率)
                        self.P_[i] -= self.lr * self.alpha * diff
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))


def _topk_candidates(S, R_train, k):
    """排除已交互物品后取每个用户的 Top-K 下标(含并列时按物品下标排序)。"""
    out = []
    for i in range(S.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        out.append(cand)
    return out


def ndcg_at_k(R_train, R_test, S, k=10):
    """NDCG@K: 隐式反馈 0/1 相关性, DCG=sum(rel/log2(rank+1))。"""
    total = 0.0
    for i, cand in enumerate(_topk_candidates(S, R_train, k)):
        dcg = sum(R_test[i, j] / np.log2(r + 2) for r, j in enumerate(cand))
        ideal = sorted(R_test[i][R_train[i] == 0], reverse=True)[:k]
        idcg = sum(v / np.log2(r + 2) for r, v in enumerate(ideal))
        total += dcg / idcg if idcg > 0 else 0.0
    return float(total / S.shape[0])


def cold_start_metrics(R_train, R_test, S, k=10, min_inter=3):
    """冷启动用户集合上的 P@K / R@K / NDCG@K 与人数。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return {"cold_p@10": 0.0, "cold_r@10": 0.0, "cold_ndcg@10": 0.0, "cold_users": 0}
    p = r = nd = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hits = [R_test[i, j] for j in cand]
        p += sum(hits) / k
        rel_total = R_test[i].sum()
        r += sum(hits) / rel_total if rel_total > 0 else 0.0
        dcg = sum(v / np.log2(rk + 2) for rk, v in enumerate(hits))
        ideal = sorted(R_test[i][R_train[i] == 0], reverse=True)[:k]
        idcg = sum(v / np.log2(rk + 2) for rk, v in enumerate(ideal))
        nd += dcg / idcg if idcg > 0 else 0.0
    n = len(cold)
    return {"cold_p@10": round(float(p / n), 4), "cold_r@10": round(float(r / n), 4),
            "cold_ndcg@10": round(float(nd / n), 4), "cold_users": int(n)}