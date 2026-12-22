# -*- coding: utf-8 -*-
"""数据层单元测试：bigram 特征、字段命名、数据规模。"""
import csv
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ml"))
import data as D  # noqa: E402


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = D.load_all(os.path.join(ROOT, "data"))

    def test_dataset_sizes_match_taskbook(self):
        self.assertEqual(len(self.d["users"]), 320)
        self.assertEqual(len(self.d["items"]), 60)
        self.assertEqual(len(self.d["inter"]), 5290)
        self.assertEqual(len(self.d["texts"]), 900)
        self.assertEqual(len(self.d["social"]), 971)
        self.assertEqual(len(self.d["context"]), len(self.d["inter"]))

    def test_context_field_is_evening(self):
        self.assertIn("is_evening", self.d["context"][0])
        self.assertNotIn("is_weekend", self.d["context"][0])
        self.assertTrue(all(r["is_evening"] in ("0", "1") for r in self.d["context"]))

    def test_noise_rate_about_5pct(self):
        n = sum(int(r["is_noise"]) for r in self.d["inter"])
        self.assertTrue(0.04 <= n / len(self.d["inter"]) <= 0.06, n)

    def test_bigram_features(self):
        texts = self.d["texts"]
        X1, _, v1, _ = D.build_text_matrix(texts, use_bigram=False)
        X2, _, v2, _ = D.build_text_matrix(texts, use_bigram=True)
        self.assertEqual(X1.shape[0], 900)
        self.assertGreater(X2.shape[1], X1.shape[1])
        # bigram 词表里应包含长度为 2 的词条
        self.assertTrue(any(len(w) == 2 for w in v2))
        self.assertFalse(any(len(w) == 2 for w in v1))

    def test_build_matrix(self):
        R = D.build_matrix(self.d["inter"], 320, 60)
        self.assertEqual(R.shape, (320, 60))
        self.assertEqual(int(R.sum()), len(self.d["inter"]) - 0)
        # 交互矩阵按 user-item 去重，行和应等于去重后的交互数
        with open(os.path.join(ROOT, "data", "interactions.csv"), encoding="utf-8") as f:
            pairs = {(r["user_id"], r["item_id"]) for r in csv.DictReader(f)}
        self.assertEqual(int(R.sum()), len(pairs))


if __name__ == "__main__":
    unittest.main()
