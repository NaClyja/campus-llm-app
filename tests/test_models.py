# -*- coding: utf-8 -*-
"""模型层单元测试：LR 梯度一致性/历史记录、KMeans 可复现与空簇、SocialMF 社交项方向。"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ml"))
import cluster  # noqa: E402
import recommend as RC  # noqa: E402
import supervised as SV  # noqa: E402


class TestSupervised(unittest.TestCase):
    def test_logreg_learns_and_records_history(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(120, 4)).astype(np.float32)
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        m = SV.LogisticRegression(lr=0.1, epochs=60, l2=0.001)
        m.fit(X[:90], y[:90], X[90:], y[90:])
        self.assertGreaterEqual((m.predict(X[90:]) == y[90:]).mean(), 0.85)
        self.assertEqual(len(m.history_), 60)
        self.assertIn("val_loss", m.history_[0])

    def test_logreg_bias_gradient_same_scale_as_weight(self):
        # 构造常量特征 X=1: 单类(全 0 标签)时唯一类别概率恒为 1, err=0; 用两类检查几何下降
        X = np.array([[1.0], [1.0], [1.0], [1.0]])
        y = np.array([0, 0, 1, 1])
        m = SV.LogisticRegression(lr=0.1, epochs=200, l2=0.0).fit(X, y)
        # 两个类别、同一特征无法区分 → 准确率约 0.5, 只验证不崩溃且历史存在
        self.assertEqual(m.w_.shape, (1, 2))
        self.assertEqual(len(m.history_), 200)
        # 偏置应与权重同阶更新: 两类样本均衡时偏置应接近 0
        self.assertLess(abs(m.b_[0] - m.b_[1]), 1e-6)


class TestCluster(unittest.TestCase):
    def test_kmeans_two_blobs(self):
        rng = np.random.default_rng(1)
        X = np.vstack([rng.normal(0, 0.1, (30, 2)), rng.normal(5, 0.1, (30, 2))])
        labels, C, inertia = cluster.kmeans(X, 2, seed=42)
        self.assertEqual(len(set(labels.tolist())), 2)
        self.assertLess(inertia, 1.0)
        s = cluster.silhouette(X, labels)
        self.assertGreater(s, 0.5)

    def test_kmeans_deterministic_same_seed(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(80, 3))
        l1, C1, i1 = cluster.kmeans(X, 3, seed=7)
        l2, C2, i2 = cluster.kmeans(X, 3, seed=7)
        self.assertTrue(np.array_equal(l1, l2))
        self.assertAlmostEqual(i1, i2)

    def test_choose_k_returns_all(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(60, 3))
        res = cluster.choose_k(X, ks=(2, 3, 4), seed=42)
        self.assertEqual([r[0] for r in res], [2, 3, 4])


class TestSocialMF(unittest.TestCase):
    def test_social_term_pulls_friends_together(self):
        """社交正则应让好友隐向量距离缩小(修正前符号为 += 会推远)。"""
        R = np.eye(6, dtype=np.float32)
        W = np.zeros((6, 6), dtype=np.float32)
        W[0, 1] = W[1, 0] = 0.9
        m_fix = RC.SocialMF(k=4, epochs=30, lr=0.02, lam=0.0, alpha=0.5, seed=42)
        m_no = RC.SocialMF(k=4, epochs=30, lr=0.02, lam=0.0, alpha=0.0, seed=42)
        m_fix.fit(R, W)
        m_no.fit(R, W)
        d_fix = np.linalg.norm(m_fix.P_[0] - m_fix.P_[1])
        d_no = np.linalg.norm(m_no.P_[0] - m_no.P_[1])
        self.assertLess(d_fix, d_no + 1e-6)

    def test_metrics_range(self):
        R = np.zeros((2, 5), dtype=np.float32)
        R[0, 0] = R[1, 0] = 1
        S = np.tile(np.arange(5, dtype=np.float32), (2, 1))
        p = RC.precision_at_k(R, R, S, k=2)
        self.assertTrue(0.0 <= p <= 1.0)


if __name__ == "__main__":
    unittest.main()
