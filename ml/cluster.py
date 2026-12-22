"""K-Means 与轮廓系数, 用于用户分群与分群数选择。"""
import numpy as np


def _kmeanspp_init(X, k, rng):
    """k-means++ 初始化: 首个质心随机, 后续按距离平方成比例抽样。"""
    n = len(X)
    C = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(C)[None, :, :]) ** 2).sum(axis=2), axis=1)
        prob = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        C.append(X[rng.choice(n, p=prob)])
    return np.array(C)


def kmeans(X, k, seed=42, iters=100):
    """K-Means: k-means++ 初始化 + 最近质心分配 + 质心更新 + 空簇重置。"""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    C = _kmeanspp_init(X, k, rng)
    labels = np.full(len(X), -1, dtype=int)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                C[j] = X[labels == j].mean(axis=0)
            else:
                # 空簇: 把离当前质心最远的样本重新指派为新的簇中心
                far = int(np.argmax(d[np.arange(len(X)), labels]))
                C[j] = X[far]
                labels[far] = j
    inertia = float(((X - C[labels]) ** 2).sum())
    return labels, C, inertia


def silhouette(X, labels):
    """轮廓系数, 取值 [-1, 1], 越大表示簇内越紧、簇间越远。"""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if len(set(labels)) < 2:
        return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42):
    """遍历候选 k, 返回 [(k, silhouette, inertia), ...]。"""
    out = []
    for k in ks:
        labels, _, inertia = kmeans(X, k, seed)
        out.append((k, silhouette(X, labels), inertia))
    return out